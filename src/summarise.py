"""Print the key numbers from results/results.json as plain tables."""
import json, sys
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/results.json"))


def ms(v):
    return f"{v[0]:.3f} ± {v[1]:.3f}" if isinstance(v, list) else f"{v:.3f}"


for ds in ("dgta", "dns_threats"):
    if ds not in R:
        continue
    r = R[ds]
    print(f"\n### {ds}  counts={r['counts_after_cleaning']} split={r['split_sizes']} rf={r['rf_params']}")
    print("rule:", {k: round(v, 3) if isinstance(v, float) else v for k, v in r["rule"].items()})
    for m, d in r["main_test"].items():
        keys = ["macro_f1", "roc_auc_ovr_macro", "normal_recall", "dga_recall", "tunneling_recall",
                "dga_precision", "tunneling_precision", "fpr"]
        print(m, " | ".join(f"{k}={ms(d[k])}" for k in keys if k in d))
    print("shortcut:", {k: v for k, v in r["shortcut_check"].items() if k != "top_tunneling_parents"})
    print("top parents:", r["shortcut_check"]["top_tunneling_parents"])
    re_ = r["realistic"]
    print("realistic n:", re_["n_normal"], re_["n_malicious"])
    for m in ("random_forest", "cnn"):
        x = re_[m]
        print(" ", m, "default", {k: round(v, 4) for k, v in x["default"].items()},
              "| fpr0.001", {k: round(v, 4) for k, v in x["at_val_fpr_0.001"].items()},
              "| fpr0.01", {k: round(v, 4) for k, v in x["at_val_fpr_0.01"].items()},
              "| hard", x["hard_normal_count"], x["hard_normal_fpr"])
    print("importance:", list(r["rf_feature_importance"].items())[:6])
    print("lofo:", r["lofo_summary"])
for k in R:
    if k.startswith("cross_"):
        c = R[k]
        print(f"\n### {k} test_n={c['test_size_after_overlap_removal']} removed={c['removed_overlap']}")
        for m in ("random_forest", "cnn"):
            d = c[m]
            print(m, {kk: round(v, 3) for kk, v in d.items() if isinstance(v, float)})
        print("tools train/test:", c["tunneling_tools_train"], c["tunneling_tools_test"])
