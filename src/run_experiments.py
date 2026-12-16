"""Run every experiment and save results to results/.

Usage:
  python src/run_experiments.py --dns-threats data/train.csv.gz data/test.csv.gz \
                                --dgta data/dgta.csv --per-class 40000
Either dataset may be left out.
"""
import argparse, json, os, pickle, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_fscore_support, f1_score, roc_auc_score,
                             confusion_matrix)

import prep
from features import BigramModel, feature_matrix, FEATURE_NAMES
import models as M

OUT = "results"
SEEDS = [0, 1, 2]
WORD_DGAS = ["suppobox", "matsnu", "gozi", "nymaim2", "pizd", "rovnix", "manuelita",
             "bigviktor", "ngioweb", "charbot", "deception"]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def metrics(y, proba=None, pred=None):
    if pred is None:
        pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    out = {"macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)}
    for i, n in prep.LABELS.items():
        out[f"{n}_precision"], out[f"{n}_recall"], out[f"{n}_f1"] = p[i], r[i], f[i]
    norm = y == 0
    out["fpr"] = float((pred[norm] != 0).mean()) if norm.any() else float("nan")
    if proba is not None and len(np.unique(y)) == 3:
        out["roc_auc_ovr_macro"] = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    return out


def binary_metrics(y, flag):
    yb = (y != 0).astype(int)
    tp = int(((flag == 1) & (yb == 1)).sum()); fp = int(((flag == 1) & (yb == 0)).sum())
    fn = int(((flag == 0) & (yb == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"binary_precision": prec, "binary_recall": rec,
            "binary_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / max(int((yb == 0).sum()), 1)}


def plot_cm(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Blues")
    names = list(prep.LABELS.values())
    ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm.tolist()


def mean_std(rows):
    df = pd.DataFrame(rows)
    return {k: (float(df[k].mean()), float(df[k].std(ddof=0))) for k in df.columns}


def prepare(df, per_class, seed=0):
    sub = prep.balanced_subset(df, per_class, seed=seed)
    tr, va, te = prep.split(sub, seed=seed)
    bg = BigramModel().fit(tr.loc[tr.label == 0, "text"])
    X = {k: feature_matrix(d["text"], bg) for k, d in (("tr", tr), ("va", va), ("te", te))}
    return sub, tr, va, te, bg, X


def run_dataset(name, df, args, R):
    log(f"\n===== {name}: {len(df):,} names after cleaning =====")
    log(df.groupby("label").size().rename(prep.LABELS).to_dict(),
        "| families:", df.groupby("label")["family"].nunique().to_dict())
    res = {"counts_after_cleaning": df.groupby("label").size().rename(prep.LABELS).to_dict(),
           "families_per_class": df.groupby("label")["family"].nunique().rename(prep.LABELS).to_dict()}

    sub, tr, va, te, bg, X = prepare(df, args.per_class, seed=0)
    res["split_sizes"] = {"train": len(tr), "val": len(va), "test": len(te)}
    log("split", res["split_sizes"])

    # --- shortcut check ---
    tun = df[df.label == 2]
    res["shortcut_check"] = {
        "distinct_tunneling_parent_domains": int(tun["reg_domain"].nunique()),
        "top_tunneling_parents": tun["reg_domain"].value_counts().head(5).to_dict(),
        "share_with_subdomain": df.assign(s=df.text.str.endswith(".~"))
                                  .groupby("label")["s"].mean().rename(prep.LABELS).to_dict(),
    }
    for feat in ("has_subdomain", "length"):
        j = FEATURE_NAMES.index(feat)
        m = M.make_rf({"max_depth": 6, "min_samples_leaf": 5}, n_estimators=50)
        m.fit(X["tr"][:, [j]], tr.label)
        res["shortcut_check"][f"macro_f1_using_only_{feat}"] = float(
            f1_score(te.label, m.predict(X["te"][:, [j]]), average="macro"))
    log("shortcut", res["shortcut_check"])

    # --- rule baseline ---
    rule = M.RuleBaseline().fit(X["va"], va.label.values)
    res["rule"] = {"entropy_limit": float(rule.e), "length_limit": int(rule.l),
                   **binary_metrics(te.label.values, rule.predict_binary(X["te"]))}
    log("rule", res["rule"])

    # --- LR, RF, CNN with 3 seeds ---
    rf_params, _ = M.tune_rf(X["tr"], tr.label, X["va"], va.label)
    res["rf_params"] = {k: (v if v is not None else "None") for k, v in rf_params.items()}
    runs = {"logreg": [], "random_forest": [], "cnn": []}
    probas = {}
    for s in SEEDS:
        s_sub, s_tr, s_va, s_te, s_bg, s_X = (sub, tr, va, te, bg, X) if s == 0 else prepare(df, args.per_class, seed=s)
        lr = M.make_logreg(s).fit(s_X["tr"], s_tr.label)
        runs["logreg"].append(metrics(s_te.label.values, lr.predict_proba(s_X["te"])))
        rf = M.make_rf(rf_params, seed=s).fit(s_X["tr"], s_tr.label)
        p_rf = rf.predict_proba(s_X["te"]); runs["random_forest"].append(metrics(s_te.label.values, p_rf))
        cnn = M.train_cnn(s_tr.text.tolist(), s_tr.label.values, s_va.text.tolist(),
                          s_va.label.values, seed=s, epochs=args.epochs)
        p_cnn = M.cnn_proba(cnn, s_te.text.tolist()); runs["cnn"].append(metrics(s_te.label.values, p_cnn))
        log(f"seed {s}: LR {runs['logreg'][-1]['macro_f1']:.4f} RF {runs['random_forest'][-1]['macro_f1']:.4f} "
            f"CNN {runs['cnn'][-1]['macro_f1']:.4f}")
        if s == 0:
            rf0, cnn0, lr0 = rf, cnn, lr
            probas = {"logreg": lr.predict_proba(X["te"]), "random_forest": p_rf, "cnn": p_cnn}
            rf_va, cnn_va = rf.predict_proba(X["va"]), M.cnn_proba(cnn, va.text.tolist())
    res["main_test"] = {k: mean_std(v) for k, v in runs.items()}
    res["confusion_matrices"] = {k: plot_cm(te.label.values, p.argmax(1), f"{name} - {k}",
                                            f"{OUT}/cm_{name}_{k}.png") for k, p in probas.items()}
    res["rf_feature_importance"] = dict(sorted(zip(FEATURE_NAMES, rf0.feature_importances_.round(4).tolist()),
                                               key=lambda x: -x[1]))

    # --- realistic ratio (99% normal) and fixed false-positive rates ---
    rng = np.random.RandomState(0)
    norm_idx = np.where(te.label == 0)[0]
    mal_idx = np.where(te.label != 0)[0]
    n_mal = max(len(norm_idx) // 99, 1)
    real_idx = np.concatenate([norm_idx, rng.choice(mal_idx, n_mal, replace=False)])
    yr = te.label.values[real_idx]
    res["realistic"] = {"n_normal": int(len(norm_idx)), "n_malicious": int(n_mal)}
    hard = (te.text.str.endswith(".~") | (X["te"][:, 0] >= 20)).values & (te.label.values == 0)
    for mname, p_te, p_va in (("random_forest", probas["random_forest"], rf_va),
                              ("cnn", probas["cnn"], cnn_va)):
        score_va = 1 - p_va[:, 0]
        score_te = 1 - p_te[:, 0]
        r = {"default": binary_metrics(yr, (p_te[real_idx].argmax(1) != 0).astype(int))}
        for target in (0.001, 0.01):
            thr = float(np.quantile(score_va[va.label.values == 0], 1 - target))
            flag = (score_te[real_idx] > thr).astype(int)
            r[f"at_val_fpr_{target}"] = {"threshold": thr, **binary_metrics(yr, flag)}
        r["hard_normal_count"] = int(hard.sum())
        r["hard_normal_fpr"] = float((p_te[hard].argmax(1) != 0).mean()) if hard.any() else None
        res["realistic"][mname] = r
    log("realistic", json.dumps(res["realistic"], default=float)[:600])

    # --- failure cases ---
    fails = []
    for mname in ("random_forest", "cnn"):
        pred = probas[mname].argmax(1)
        wrong = np.where(pred != te.label.values)[0]
        conf = probas[mname][wrong, pred[wrong]]
        for i in wrong[np.argsort(-conf)][:25]:
            fails.append({"model": mname, "name": te.name[i], "model_input": te.text[i],
                          "family": te.family[i], "true": prep.LABELS[te.label[i]],
                          "predicted": prep.LABELS[pred[i]],
                          "confidence": round(float(probas[mname][i, pred[i]]), 4)})
    pd.DataFrame(fails).to_csv(f"{OUT}/failure_cases_{name}.csv", index=False)
    per_fam = te.assign(rf_ok=probas["random_forest"].argmax(1) == te.label,
                        cnn_ok=probas["cnn"].argmax(1) == te.label)
    per_fam = per_fam[per_fam.label != 0].groupby(["label", "family"]).agg(
        n=("name", "size"), rf_recall=("rf_ok", "mean"), cnn_recall=("cnn_ok", "mean")).reset_index()
    per_fam["label"] = per_fam["label"].map(prep.LABELS)
    per_fam.to_csv(f"{OUT}/per_family_recall_{name}.csv", index=False)

    # --- leave-one-family-out ---
    fam_counts = sub[sub.label != 0].groupby(["label", "family"]).size()
    fams = [(l, f) for (l, f), n in fam_counts.items() if n >= args.min_family and
            sub[sub.label == l].family.nunique() > 1]
    if fams:
        log(f"LOFO over {len(fams)} families")
        lofo = []
        dga_fams = sorted([f for l, f in fams if l == 1], key=lambda f: -fam_counts[(1, f)])
        cnn_fams = set([f for f in dga_fams if any(w in f for w in WORD_DGAS)][:5])
        cnn_fams |= set(dga_fams[:max(0, args.cnn_lofo - len(cnn_fams) - 2)])
        cnn_fams |= set(f for l, f in fams if l == 2)
        for l, f in fams:
            held = sub[(sub.label == l) & (sub.family == f)]
            keep_tr = tr[~((tr.label == l) & (tr.family == f))]
            keep_va = va[~((va.label == l) & (va.family == f))]
            # normal training names are unchanged, so the bigram model and the
            # training features can be reused; only the held-out family is dropped
            mask = ~((tr.label == l) & (tr.family == f)).values
            Xtr = X["tr"][mask]; Xh = feature_matrix(held.text, bg)
            rf = M.make_rf(rf_params, seed=0, n_estimators=80).fit(Xtr, keep_tr.label)
            pr = rf.predict(Xh)
            row = {"class": prep.LABELS[l], "family": f, "n_held_out": len(held),
                   "rf_correct_class": float((pr == l).mean()),
                   "rf_flagged_not_normal": float((pr != 0).mean())}
            if f in cnn_fams:
                c = M.train_cnn(keep_tr.text.tolist(), keep_tr.label.values, keep_va.text.tolist(),
                                keep_va.label.values, seed=0, epochs=max(3, args.epochs - 2))
                pc = M.cnn_proba(c, held.text.tolist()).argmax(1)
                row.update({"cnn_correct_class": float((pc == l).mean()),
                            "cnn_flagged_not_normal": float((pc != 0).mean())})
            lofo.append(row)
            log("LOFO", row)
        lofo = pd.DataFrame(lofo).sort_values("rf_flagged_not_normal")
        lofo.to_csv(f"{OUT}/lofo_{name}.csv", index=False)
        res["lofo_summary"] = {
            "families_tested_rf": int(len(lofo)),
            "families_tested_cnn": int(lofo.get("cnn_correct_class", pd.Series(dtype=float)).notna().sum()),
            "rf_mean_flagged": float(lofo.rf_flagged_not_normal.mean()),
            "rf_families_below_50pct_flagged": lofo.loc[lofo.rf_flagged_not_normal < 0.5, "family"].tolist(),
        }
        fig, ax = plt.subplots(figsize=(7, max(3, 0.18 * len(lofo))))
        ax.barh(lofo.family, lofo.rf_flagged_not_normal, color="#4C72B0")
        ax.set_xlabel("Share of held-out family flagged as not normal (RF)")
        ax.set_xlim(0, 1); ax.tick_params(axis="y", labelsize=7)
        ax.set_title(f"Leave-one-family-out - {name}", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{OUT}/lofo_{name}.png", dpi=150); plt.close(fig)
    else:
        res["lofo_summary"] = "Not possible: no family / tool names in this dataset."
        log("LOFO skipped (no family labels)")

    R[name] = res
    return {"rf": rf0, "cnn": cnn0, "bigram": bg, "rf_params": rf_params, "sub": sub,
            "tr": tr, "va": va, "te": te}


def cross_dataset(A, B, nameA, nameB, args, R):
    """Train on A, test on B (B cleaned of anything that appears in A)."""
    log(f"\n===== cross: train {nameA} -> test {nameB} =====")
    tr, va = A["tr"], A["va"]
    teB = prep.remove_cross_overlap(pd.concat([A["sub"]]), B["te"])
    bg = BigramModel().fit(tr.loc[tr.label == 0, "text"])
    Xtr, Xte = feature_matrix(tr.text, bg), feature_matrix(teB.text, bg)
    rf = M.make_rf(A["rf_params"], seed=0).fit(Xtr, tr.label)
    out = {"test_size_after_overlap_removal": len(teB),
           "removed_overlap": int(len(B["te"]) - len(teB)),
           "random_forest": metrics(teB.label.values, rf.predict_proba(Xte)),
           "cnn": metrics(teB.label.values, M.cnn_proba(A["cnn"], teB.text.tolist()))}
    tA = set(A["sub"].loc[A["sub"].label == 2, "family"]); tB = set(teB.loc[teB.label == 2, "family"])
    out["tunneling_tools_train"], out["tunneling_tools_test"] = sorted(tA), sorted(tB)
    R[f"cross_{nameA}_to_{nameB}"] = out
    log(json.dumps(out, default=float)[:700])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dns-threats", nargs="*", default=[])
    ap.add_argument("--dgta", nargs="*", default=[])
    ap.add_argument("--per-class", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--min-family", type=int, default=200)
    ap.add_argument("--cnn-lofo", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs("artifacts", exist_ok=True)
    t0 = time.time(); R = {"settings": vars(args)}; trained = {}
    data = {}
    if args.dns_threats:
        data["dns_threats"] = prep.standardise(prep.presample(prep.load_dns_threats(args.dns_threats)))
    if args.dgta:
        data["dgta"] = prep.standardise(prep.presample(prep.load_dgta(args.dgta)))
    for n, d in data.items():
        trained[n] = run_dataset(n, d, args, R)
        json.dump(R, open(f"{OUT}/results.json", "w"), indent=2, default=float)
    if len(trained) == 2:
        cross_dataset(trained["dgta"], trained["dns_threats"], "dgta", "dns_threats", args, R)
        cross_dataset(trained["dns_threats"], trained["dgta"], "dns_threats", "dgta", args, R)
    # save demo model (DGTA if present: more classes and harder normal names)
    best = trained.get("dgta") or trained.get("dns_threats")
    joblib.dump(best["rf"], "artifacts/rf.joblib")
    best["cnn"].save("artifacts/cnn.keras")
    pickle.dump(best["bigram"], open("artifacts/bigram.pkl", "wb"))
    R["runtime_minutes"] = (time.time() - t0) / 60
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=2, default=float)
    open(f"{OUT}/log.txt", "w").write("\n".join(LOG))
    log(f"done in {R['runtime_minutes']:.1f} min")


if __name__ == "__main__":
    main()
