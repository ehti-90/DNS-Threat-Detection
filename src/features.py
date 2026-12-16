"""Domain name parsing and hand-made features.

Shortcut fix: the model never sees the TLD, and when a name has a subdomain,
the parent (registered) domain is replaced by a placeholder "~".
So "4a6f686e.evil.com" -> "4a6f686e.~" and "xkcjdq.ru" -> "xkcjdq".
A leading "www." is dropped first, so "www.example.com" -> "example".
"""
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import tldextract

# Offline: use the bundled public suffix list snapshot (no network call).
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

VOWELS = set("aeiou")
CONSONANTS = set("bcdfghjklmnpqrstvwxyz")
HEX = set("0123456789abcdef")


def clean(name: str) -> str:
    """Lowercase (DNS is case-insensitive) and map every character that is not
    allowed in a hostname (+, /, raw bytes ...) to a single '*' symbol."""
    if isinstance(name, bytes):
        name = name.decode("latin-1")
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9_\-\.]", "*", name)
    return name.strip(".")


def split_name(name: str):
    """Return (subdomain, domain, suffix)."""
    e = _EXTRACT(name)
    return e.subdomain, e.domain, e.suffix


def model_text(name: str) -> str:
    """Text the models see (TLD removed, parent domain masked if subdomain)."""
    sub, dom, _ = split_name(name)
    sub = re.sub(r"^(www\d*\.)+|^(www\d*)$", "", sub)  # 'www.' carries no signal
    if sub:
        return sub + ".~"
    return dom if dom else name


def registered_domain(name: str) -> str:
    sub, dom, suf = split_name(name)
    return f"{dom}.{suf}" if suf else dom


def entropy(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def max_run(s: str, charset) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if ch in charset else 0
        best = max(best, cur)
    return best


# ---------- word coverage (for word-based DGAs) ----------
_WORDS = None


def _words():
    global _WORDS
    if _WORDS is None:
        from wordfreq import top_n_list
        _WORDS = {w for w in top_n_list("en", 30000) if w.isalpha() and len(w) >= 3}
    return _WORDS


@lru_cache(maxsize=200000)
def word_coverage(label: str) -> float:
    """Share of letters covered by English words (len>=3), using a simple DP."""
    s = re.sub(r"[^a-z]", "", label)[:40]
    if len(s) < 3:
        return 0.0
    W = _words()
    n = len(s)
    best = [0] * (n + 1)  # best[i] = max covered letters in s[:i]
    for i in range(1, n + 1):
        best[i] = best[i - 1]
        for L in range(3, min(12, i) + 1):
            if s[i - L:i] in W:
                best[i] = max(best[i], best[i - L] + L)
    return best[n] / n


# ---------- character bigram score, fitted on normal training names ----------
class BigramModel:
    def __init__(self):
        self.logp = {}
        self.default = -10.0

    def fit(self, texts):
        c = Counter()
        for t in texts:
            t = "^" + t + "$"
            c.update(t[i:i + 2] for i in range(len(t) - 1))
        total = sum(c.values())
        self.logp = {k: math.log(v / total) for k, v in c.items()}
        self.default = math.log(0.5 / total)
        return self

    def score(self, t: str) -> float:
        t = "^" + t + "$"
        grams = [t[i:i + 2] for i in range(len(t) - 1)]
        return float(np.mean([self.logp.get(g, self.default) for g in grams]))


FEATURE_NAMES = [
    "length", "entropy", "digit_ratio", "vowel_ratio", "hex_ratio",
    "num_parts", "longest_part", "max_consonant_run", "max_digit_run",
    "has_subdomain", "bigram_score", "word_coverage", "bad_char_ratio",
]


def features_one(text: str, bigram: BigramModel) -> list:
    letters = text.replace(".", "").replace("~", "")
    n = max(len(letters), 1)
    parts = [p for p in text.split(".") if p and p != "~"]
    longest = max(parts, key=len) if parts else ""
    return [
        len(letters),
        entropy(letters),
        sum(ch.isdigit() for ch in letters) / n,
        sum(ch in VOWELS for ch in letters) / n,
        sum(ch in HEX for ch in letters) / n,
        len(parts),
        len(longest),
        max_run(letters, CONSONANTS),
        max_run(letters, set("0123456789")),
        1 if text.endswith(".~") else 0,
        bigram.score(text),
        word_coverage(longest),
        letters.count("*") / n,
    ]


def feature_matrix(texts, bigram: BigramModel) -> np.ndarray:
    return np.array([features_one(t, bigram) for t in texts], dtype=np.float32)
