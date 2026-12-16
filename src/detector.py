"""v2 detector: ensemble model + uncertain band + allowlist + behaviour check.

Used by the demo (app.py), the command line (predict.py) and the evaluation in
train_v2.py, so the tested logic is exactly the logic that runs in the demo.

Decision for one name:
  1. allowlist   - the registered domain is a known-good domain  -> normal
  2. model       - weighted average of gradient boosting (hand-made features) and
                   the character CNN.  malicious score s = 1 - P(normal)
                     s <= low   -> normal
                     s >= high  -> dga or tunneling (whichever is more likely)
                     otherwise  -> uncertain (send to a person)
  3. behaviour   - only for lists / PCAPs: when one parent domain receives many
                   distinct, long subdomains that the model mostly finds
                   suspicious, every name under it is tunneling.
"""
import gzip, json, os, pickle
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd

import features as F  # noqa: needed so pickle can find BigramModel
from features import clean, model_text, feature_matrix, registered_domain, split_name
import models as M

LABELS = ["normal", "dga", "tunneling"]


def decide(p, low, high):
    """p: (n, 3) ensemble probabilities -> verdict strings and malicious scores."""
    s = 1.0 - p[:, 0]
    mal = np.where(p[:, 1] >= p[:, 2], "dga", "tunneling")
    verdict = np.where(s >= high, mal, np.where(s <= low, "normal", "uncertain"))
    return verdict, s


def behaviour_flags(names, scores, allow=frozenset(), min_unique=10, min_median_len=20, min_median_score=0.5):
    """Parents that receive many distinct, long, suspicious-looking subdomains
    (typical of tunneling). `scores` are the model's malicious scores for `names`.
    Returns {parent: reason} for the parents that trip the rule."""
    rows = []
    for n, s in zip(names, scores):
        sub, dom, suf = split_name(n)
        if sub and dom:
            rows.append((f"{dom}.{suf}" if suf else dom, sub, float(s)))
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["parent", "sub", "score"]).drop_duplicates(subset=["parent", "sub"])
    out = {}
    for parent, g in df.groupby("parent"):
        if parent in allow or len(g) < min_unique:
            continue
        med_len = float(g["sub"].str.len().median())
        med_score = float(g["score"].median())
        if med_len >= min_median_len and med_score >= min_median_score:
            out[parent] = (f"behaviour: {len(g)} distinct subdomains under {parent} "
                           f"(median length {med_len:.0f}, median score {med_score:.2f})")
    return out


class Detector:
    def __init__(self, art_dir="artifacts_v2"):
        import joblib
        import tensorflow as tf
        cfg = json.load(open(os.path.join(art_dir, "config.json")))
        self.low, self.high = cfg["low"], cfg["high"]
        self.w_cnn = cfg.get("w_cnn", 0.5)
        self.behaviour_cfg = cfg.get("behaviour", {})
        self.gb = joblib.load(os.path.join(art_dir, "gb.joblib"))
        self.bigram = pickle.load(open(os.path.join(art_dir, "bigram.pkl"), "rb"))
        self.cnn = tf.keras.models.load_model(os.path.join(art_dir, "cnn.keras"))
        al = os.path.join(art_dir, "allowlist.txt.gz")
        self.allow = frozenset(gzip.open(al, "rt").read().split()) if os.path.exists(al) else frozenset()

    def proba(self, texts):
        p_gb = self.gb.predict_proba(feature_matrix(texts, self.bigram))
        p_cnn = M.cnn_proba(self.cnn, texts)
        return (1 - self.w_cnn) * p_gb + self.w_cnn * p_cnn

    def classify(self, names, behaviour=None):
        """behaviour=None: use the behaviour check when more than one name is given."""
        names = [clean(n) for n in names]
        names = [n for n in names if n]
        if not names:
            return pd.DataFrame(columns=["domain", "model_input", "verdict", "confidence",
                                         "malicious_score", "alert", "reason"])
        texts = [model_text(n) for n in names]
        p = self.proba(texts)
        verdict, s = decide(p, self.low, self.high)
        verdict = verdict.astype(object)
        idx = {"normal": 0, "dga": 1, "tunneling": 2}
        conf = np.array([p[i, idx[v]] if v in idx else s[i] for i, v in enumerate(verdict)])
        reason = np.where(verdict == "uncertain",
                          "model unsure (score between thresholds)", "model").astype(object)

        regs = [registered_domain(n) for n in names]
        for i, r in enumerate(regs):
            if r in self.allow:
                verdict[i], conf[i], reason[i] = "normal", 1.0, "known domain (allowlist)"

        if behaviour is None:
            behaviour = len(names) > 1
        if behaviour:
            flags = behaviour_flags(names, s, self.allow, **self.behaviour_cfg)
            for i, r in enumerate(regs):
                if r in flags and split_name(names[i])[0]:
                    verdict[i], reason[i] = "tunneling", flags[r]
                    conf[i] = max(conf[i], p[i, 2])

        return pd.DataFrame({"domain": names, "model_input": texts, "verdict": verdict,
                             "confidence": np.round(conf, 4), "malicious_score": np.round(s, 4),
                             "alert": np.isin(verdict, ["dga", "tunneling"]), "reason": reason})
