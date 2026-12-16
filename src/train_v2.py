"""Train and evaluate the v2 detector on BOTH datasets combined.

Usage (from the dnsdetect folder):
  python src/train_v2.py --dns-threats data/train_combined_multiclass.csv.gz data/test_combined_multiclass.csv.gz \
                         --dgta data/gta-v1.parquet
  add --scale 0.05 for a quick check run.

Writes the demo model to artifacts_v2/ and the evaluation to results_v2/.
"""
import argparse, gzip, json, os, pickle, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

import prep
import models as M
from features import BigramModel, feature_matrix, FEATURE_NAMES, registered_domain
from detector import decide, behaviour_flags, LABELS

ART, OUT = "artifacts_v2", "results_v2"
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def load(args):
    a = prep.load_dns_threats(args.dns_threats)
    a["family"] = "dnsthreats_" + a["family"]
    a = prep.standardise(prep.presample(a, normal_cap=10**7, family_cap=10**7))
    b = prep.standardise(prep.presample(prep.load_dgta(args.dgta), normal_cap=10**7, family_cap=40000))
    df = pd.concat([a, b], ignore_index=True)
    # a masked text that carries different labels in the two datasets is ambiguous
    nlab = df.groupby("text")["label"].nunique()
    df = df[df["text"].map(nlab) == 1].drop_duplicates(subset=["text", "label"])
    return df.reset_index(drop=True)


def subset(df, scale, seed=0):
    """Normal and DGA from both datasets; every tunneling name we have."""
    plan = {"dns_threats": (125000, 80000), "dgta": (125000, 170000)}
    parts = []
    for ds, (n_norm, n_dga) in plan.items():
        d = df[df.dataset == ds]
        nrm = d[d.label == 0]
        parts.append(nrm.sample(min(len(nrm), int(n_norm * scale)), random_state=seed))
        g = d[d.label == 1].sample(frac=1, random_state=seed)
        cap = max(int(n_dga * scale) // max(g.family.nunique(), 1), 1)
        parts.append(g[g.groupby("family").cumcount() < cap])
        t = d[d.label == 2]
        parts.append(t.sample(min(len(t), max(int(len(t) * min(scale * 4, 1)), 50)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def forced_metrics(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    out = {"macro_f1": float(f1_score(y, pred, average="macro")),
           "roc_auc_ovr_macro": float(roc_auc_score(y, p, multi_class="ovr", average="macro")),
           "false_positive_rate": float((pred[y == 0] != 0).mean()),
           "false_negative_rate": float((pred[y != 0] == 0).mean())}
    for i, n in enumerate(LABELS):
        out[f"{n}_precision"], out[f"{n}_recall"], out[f"{n}_f1"] = float(pr[i]), float(rc[i]), float(f1[i])
    return out


def decided_metrics(y, verdict):
    """Metrics for the final 4-way output (normal / dga / tunneling / uncertain)."""
    yn = np.array(LABELS)[y]
    nrm, mal = y == 0, y != 0
    dec = verdict != "uncertain"
    out = {
        "n": int(len(y)),
        "uncertain_rate": float((~dec).mean()),
        "uncertain_rate_normal": float((verdict[nrm] == "uncertain").mean()) if nrm.any() else None,
        "uncertain_rate_malicious": float((verdict[mal] == "uncertain").mean()) if mal.any() else None,
        # errors among everything (uncertain is not counted as an error, it is a referral)
        "false_positive_rate": float(np.isin(verdict[nrm], ["dga", "tunneling"]).mean()) if nrm.any() else None,
        "false_negative_rate": float((verdict[mal] == "normal").mean()) if mal.any() else None,
        "accuracy_on_decided": float((verdict[dec] == yn[dec]).mean()) if dec.any() else None,
        "malicious_detected_rate": float(np.isin(verdict[mal], ["dga", "tunneling"]).mean()) if mal.any() else None,
    }
    cm = pd.crosstab(pd.Series(yn, name="true"), pd.Series(verdict, name="verdict"))
    out["confusion"] = {r: {c: int(cm.loc[r, c]) for c in cm.columns} for r in cm.index}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dns-threats", nargs="+", required=True)
    ap.add_argument("--dgta", nargs="+", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=20, help="maximum; early stopping usually ends sooner")
    ap.add_argument("--max-uncertain", type=float, default=0.10,
                    help="pick the strictest (false-positive, false-negative) target whose validation uncertain rate is at most this")
    args = ap.parse_args()
    os.makedirs(ART, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); R = {"settings": vars(args)}

    df = load(args)
    log("loaded", len(df), df.groupby(["dataset", "label"]).size().to_dict())
    sub = subset(df, args.scale)
    tr, va, te = prep.split(sub, seed=0, test=0.15, val=0.10)
    R["sizes"] = {k: {"total": len(d), **{LABELS[l]: int(n) for l, n in d.label.value_counts().sort_index().items()}}
                  for k, d in (("train", tr), ("val", va), ("test", te))}
    log("split", R["sizes"])

    # ---- gradient boosting on hand-made features ----
    bg = BigramModel().fit(tr.loc[tr.label == 0, "text"])
    X = {k: feature_matrix(d.text.tolist(), bg) for k, d in (("tr", tr), ("va", va), ("te", te))}
    log("features done", round((time.time() - t0) / 60, 1), "min")
    gb = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1, max_leaf_nodes=63,
                                        min_samples_leaf=40, l2_regularization=1.0,
                                        class_weight="balanced", early_stopping=True,
                                        validation_fraction=0.1, n_iter_no_change=20, random_state=0)
    gb.fit(X["tr"], tr.label.values)
    log("gradient boosting done, iterations:", gb.n_iter_, round((time.time() - t0) / 60, 1), "min")

    # ---- character CNN (larger than v1) ----
    cnn = M.train_cnn(tr.text.tolist(), tr.label.values, va.text.tolist(), va.label.values,
                      seed=0, epochs=args.epochs, filters=128, dense=128, batch_size=1024, verbose=2,
                      patience=3)
    log("cnn done", round((time.time() - t0) / 60, 1), "min")

    P = {}
    for k, d in (("va", va), ("te", te)):
        P[k] = {"gradient_boosting": gb.predict_proba(X[k]), "cnn": M.cnn_proba(cnn, d.text.tolist())}

    # ---- ensemble weight: lowest validation log-loss ----
    yv, yt = va.label.values, te.label.values
    def logloss(p, y):
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1))))
    ws = np.round(np.arange(0, 1.01, 0.1), 1)
    ll = {float(w): logloss((1 - w) * P["va"]["gradient_boosting"] + w * P["va"]["cnn"], yv) for w in ws}
    w_cnn = min(ll, key=ll.get)
    R["ensemble_weight_cnn"] = w_cnn; R["ensemble_val_logloss"] = ll
    for k in P:
        P[k]["ensemble"] = (1 - w_cnn) * P[k]["gradient_boosting"] + w_cnn * P[k]["cnn"]
    log("cnn weight", w_cnn, ll)
    np.savez_compressed(f"{OUT}/probs.npz", **{f"{k}_{m}": p for k in P for m, p in P[k].items()}, yv=yv, yt=yt)

    # ---- thresholds from validation: trade-off between errors and "uncertain" ----
    def thresholds(s, y, fpr, fnr):
        high = float(np.quantile(s[y == 0], 1 - fpr)); low = float(np.quantile(s[y != 0], fnr))
        if low >= high:  # classes separate: no uncertain band needed
            low = high = (low + high) / 2
        return low, high
    s_va, s_te = 1 - P["va"]["ensemble"][:, 0], 1 - P["te"]["ensemble"][:, 0]
    tradeoff = []
    for fpr, fnr in [(0.001, 0.005), (0.002, 0.01), (0.005, 0.01), (0.005, 0.02),
                     (0.01, 0.02), (0.01, 0.03), (0.02, 0.05)]:
        lo, hi = thresholds(s_va, yv, fpr, fnr)
        v_val, _ = decide(P["va"]["ensemble"], lo, hi)
        v_te, _ = decide(P["te"]["ensemble"], lo, hi)
        m = decided_metrics(yt, v_te)
        tradeoff.append({"target_fpr": fpr, "target_fnr": fnr, "low": lo, "high": hi,
                         "val_uncertain": float((v_val == "uncertain").mean()),
                         **{k: m[k] for k in ("uncertain_rate", "false_positive_rate", "false_negative_rate",
                                              "accuracy_on_decided", "malicious_detected_rate")}})
    pd.DataFrame(tradeoff).to_csv(f"{OUT}/threshold_tradeoff.csv", index=False)
    R["threshold_tradeoff"] = tradeoff
    chosen = next((t for t in tradeoff if t["val_uncertain"] <= args.max_uncertain), tradeoff[-1])
    low, high = chosen["low"], chosen["high"]
    R["thresholds"] = {"low": low, "high": high, "target_fpr": chosen["target_fpr"], "target_fnr": chosen["target_fnr"]}
    log("trade-off\n" + pd.DataFrame(tradeoff).round(4).to_string())
    log("chosen", R["thresholds"])

    # ---- test results ----
    R["test_forced_argmax"] = {m: forced_metrics(yt, p) for m, p in P["te"].items()}
    verdict, s = decide(P["te"]["ensemble"], low, high)
    R["test_final"] = decided_metrics(yt, verdict)
    R["test_final_by_dataset"] = {ds: decided_metrics(yt[(te.dataset == ds).values], verdict[(te.dataset == ds).values])
                                  for ds in ("dns_threats", "dgta")}
    fam = te[te.label != 0].assign(v=verdict[(te.label != 0).values])
    fam = fam.groupby(["dataset", "family"]).agg(n=("v", "size"),
            detected=("v", lambda v: float(np.isin(v, ["dga", "tunneling"]).mean())),
            uncertain=("v", lambda v: float((v == "uncertain").mean())),
            missed=("v", lambda v: float((v == "normal").mean()))).reset_index().sort_values("detected")
    fam.to_csv(f"{OUT}/per_family_test.csv", index=False)
    R["weakest_families"] = fam.head(10).to_dict("records")

    # errors to look at
    yn = np.array(LABELS)[yt]
    err = te.assign(true=yn, verdict=verdict, score=np.round(s, 4))
    err = err[(err.verdict != "uncertain") & (err.verdict != err.true)]
    err[["dataset", "family", "name", "text", "true", "verdict", "score"]].head(300).to_csv(f"{OUT}/errors_test.csv", index=False)

    # ---- behaviour rule on the test set (parents unmasked) ----
    bcfg = {"min_unique": 10, "min_median_len": 20, "min_median_score": 0.5}
    flags = behaviour_flags(te.name.tolist(), s, **bcfg)
    hit = te.reg_domain.isin(flags.keys()).values & te.text.str.endswith(".~").values
    after = verdict.copy().astype(object); after[hit] = "tunneling"
    R["behaviour_rule_test"] = {
        "parents_flagged": len(flags), "flagged_parents": sorted(flags),
        "normal_names_flagged": int((hit & (yt == 0)).sum()), "normal_total": int((yt == 0).sum()),
        "dga_names_flagged": int((hit & (yt == 1)).sum()),
        "tunneling_names_flagged": int((hit & (yt == 2)).sum()), "tunneling_total": int((yt == 2).sum()),
        "final_with_behaviour": {k: v for k, v in decided_metrics(yt, after.astype(str)).items() if k != "confusion"}}
    te[hit & (yt == 0)][["name", "reg_domain"]].head(50).to_csv(f"{OUT}/behaviour_flagged_normals.csv", index=False)
    log("behaviour", {k: v for k, v in R["behaviour_rule_test"].items() if k != "final_with_behaviour"})

    # ---- allowlist ----
    mal_regs = set(df.loc[df.label != 0, "reg_domain"])
    held = set(va.reg_domain) | set(te.reg_domain)
    eval_allow = set(df.loc[df.label == 0, "reg_domain"]) - mal_regs - held
    R["allowlist_eval_note"] = "built without any validation/test registered domains, so it cannot change the test numbers above"
    R["allowlist_test_normal_hits"] = int(te[yt == 0].reg_domain.isin(eval_allow).sum())
    ship_allow = sorted(set(df.loc[df.label == 0, "reg_domain"]) - mal_regs)
    with gzip.open(f"{ART}/allowlist.txt.gz", "wt") as f:
        f.write("\n".join(ship_allow))
    R["allowlist_size_shipped"] = len(ship_allow)

    # ---- sanity examples (made-up names, not from the datasets) ----
    R["thresholds_used_in_demo"] = {"low": low, "high": high}
    joblib.dump(gb, f"{ART}/gb.joblib", compress=3)
    cnn.save(f"{ART}/cnn.keras")
    pickle.dump(bg, open(f"{ART}/bigram.pkl", "wb"))
    json.dump({"low": low, "high": high, "w_cnn": w_cnn, "behaviour": bcfg,
               "trained_on": "DNS Threats + DGTA-BENCH", "features": FEATURE_NAMES},
              open(f"{ART}/config.json", "w"), indent=2)

    R["runtime_minutes"] = (time.time() - t0) / 60
    json.dump(R, open(f"{OUT}/metrics.json", "w"), indent=2, default=float)
    open(f"{OUT}/log.txt", "w").write("\n".join(LOG))
    log(json.dumps({"final": {k: v for k, v in R["test_final"].items() if k != "confusion"},
                    "forced": {m: round(v["macro_f1"], 4) for m, v in R["test_forced_argmax"].items()}}, indent=1))
    log(f"done in {R['runtime_minutes']:.1f} min")


if __name__ == "__main__":
    main()
