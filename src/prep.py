"""Load, clean, label and split both datasets into one standard table.

Output columns: name, text, reg_domain, label (0 normal, 1 DGA, 2 tunneling),
family, dataset.
"""
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from features import clean, model_text, registered_domain

LABELS = {0: "normal", 1: "dga", 2: "tunneling"}
TUNNEL_TOOLS = ["dns2tcp", "dnscapy", "iodine", "tuns", "dnscat", "dnsexfiltrator",
                "tunnel", "dnsexfil", "ozyman", "heyoka", "cobalt"]
NORMAL_WORDS = ["legit", "benign", "normal", "alexa", "majestic", "tranco",
                "umbrella", "opendns", "cdn", "safe", "clean"]


def _find_domain_col(df):
    best, best_score = None, -1
    for c in df.columns:
        if not (df[c].dtype == object or pd.api.types.is_string_dtype(df[c])):
            continue
        s = df[c].dropna().head(2000).map(
            lambda b: b.decode("latin-1") if isinstance(b, bytes) else str(b))
        score = s.str.contains(r"^[A-Za-z0-9_\-\.]+\.[A-Za-z0-9\-]+\.?$").mean()
        if score > best_score:
            best, best_score = c, score
    return best


def family_to_label(fam: str) -> int:
    f = str(fam).lower()
    if any(w in f for w in NORMAL_WORDS):
        return 0
    if any(t in f for t in TUNNEL_TOOLS):
        return 2
    return 1


def read_any(path):
    p = str(path).lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_dns_threats(paths):
    """DNS Threats (Palau et al.). Labels in last column 'class': 0/1/2."""
    frames = [read_any(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    dcol = _find_domain_col(df)
    lcol = "class" if "class" in df.columns else df.columns[-1]
    fcol = next((c for c in df.columns if c.lower() in
                 ("family", "subclass", "malware_family", "tool", "source")), None)
    out = pd.DataFrame({"name": df[dcol].astype(str),
                        "label": df[lcol].astype(int)})
    out["family"] = df[fcol].astype(str) if fcol else out["label"].map(LABELS)
    out["dataset"] = "dns_threats"
    return out


def load_dgta(paths):
    """DGTA-BENCH. Label column holds the class / family name."""
    frames = [read_any(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    dcol = _find_domain_col(df)
    others = [c for c in df.columns if c != dcol]
    # family column = text column with a modest number of distinct values
    fcol = min(others, key=lambda c: df[c].nunique())
    cand = [c for c in others if 2 < df[c].nunique() <= 200]
    if cand:
        fcol = max(cand, key=lambda c: df[c].nunique())
    names = df[dcol].map(lambda b: b.decode("latin-1") if isinstance(b, bytes) else str(b))
    out = pd.DataFrame({"name": names,
                        "family": df[fcol].astype(str).str.lower().str.strip()})
    out["label"] = out["family"].map(family_to_label)
    out["dataset"] = "dgta"
    return out


def standardise(df):
    df = df.copy()
    df["name"] = df["name"].map(clean)
    df = df[df["name"].str.len() > 0]
    df = df[df["name"].str.contains(r"[a-z0-9*]")]
    df["text"] = df["name"].map(model_text)
    df["reg_domain"] = df["name"].map(registered_domain)
    df = df.drop_duplicates(subset=["name"])
    # drop masked texts that appear with more than one label (ambiguous)
    nlab = df.groupby("text")["label"].nunique()
    df = df[df["text"].map(nlab) == 1]
    df = df.drop_duplicates(subset=["text", "label"])
    return df.reset_index(drop=True)


def remove_cross_overlap(a, b):
    """Remove from b every name or masked text that also appears in a."""
    names, texts = set(a["name"]), set(a["text"])
    return b[~b["name"].isin(names) & ~b["text"].isin(texts)].reset_index(drop=True)


def balanced_subset(df, per_class, seed=0, per_family_cap=None):
    rng = np.random.RandomState(seed)
    parts = []
    for lab, g in df.groupby("label"):
        if lab != 0 and g["family"].nunique() > 1:
            cap = per_family_cap or max(per_class // g["family"].nunique(), 1)
            g = g.sample(frac=1, random_state=seed)
            g = g[g.groupby("family").cumcount() < cap]
        if len(g) > per_class:
            g = g.sample(per_class, random_state=seed)
        parts.append(g)
    return pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)


def group_key(df):
    # normal: whole registered domain (www.x.com and mail.x.com stay together)
    # malicious: the masked text itself
    return np.where(df["label"] == 0, df["reg_domain"], df["text"])


def split(df, seed=0, test=0.2, val=0.1):
    g = group_key(df)
    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    tr, te = next(gss.split(df, groups=g))
    trdf, tedf = df.iloc[tr], df.iloc[te]
    g2 = group_key(trdf)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr2, va = next(gss2.split(trdf, groups=g2))
    return (trdf.iloc[tr2].reset_index(drop=True),
            trdf.iloc[va].reset_index(drop=True),
            tedf.reset_index(drop=True))


def presample(df, normal_cap=200000, family_cap=30000, seed=0):
    """Cap very large classes before cleaning, to keep run time short.
    The balanced training subset is drawn later from what is left."""
    df = df.sample(frac=1, random_state=seed)
    cap = np.where(df["label"] == 0, normal_cap, family_cap)
    if df.loc[df.label != 0, "family"].nunique() <= 2:  # no family names
        cap = np.where(df["label"] == 0, normal_cap, normal_cap)
    keep = df.groupby(["label", "family"]).cumcount().values < cap
    return df[keep].reset_index(drop=True)
