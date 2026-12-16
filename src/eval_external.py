"""Test the shipped v2 detector on an outside labelled file it was not built from.

Made for dga_domains_full.csv (Cucchiarelli et al. 2021): no header, columns
label (dga / legit), family, domain. Also measures how much of the file appears
in our own datasets, and reports results on the part the model never saw.

  python src\\eval_external.py dga_domains_full.csv ^
      --dns-threats data\\train_combined_multiclass.csv.gz data\\test_combined_multiclass.csv.gz ^
      --dgta data\\gta-v1.parquet
"""
import argparse, json, os, sys, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep, train_v2
from detector import Detector
from predict import domains_from_csv


def summary(d):
    leg, mal = d[d.label == "legit"], d[d.label == "dga"]
    firm = d[d.verdict != "uncertain"]
    right = ((firm.label == "legit") & (firm.verdict == "normal")) | \
            ((firm.label == "dga") & firm.verdict.isin(["dga", "tunneling"]))
    r = lambda x: None if pd.isna(x) else round(float(x), 4)
    return {"names": len(d), "legit": len(leg), "dga": len(mal),
            "uncertain": r((d.verdict == "uncertain").mean()),
            "false_positive_rate": r(leg.verdict.isin(["dga", "tunneling"]).mean()),
            "legit_uncertain": r((leg.verdict == "uncertain").mean()),
            "false_negative_rate": r((mal.verdict == "normal").mean()),
            "dga_caught": r(mal.verdict.isin(["dga", "tunneling"]).mean()),
            "dga_uncertain": r((mal.verdict == "uncertain").mean()),
            "accuracy_on_firm_answers": r(right.mean()),
            "legit_decided_by_allowlist": r(leg.reason.str.contains("allowlist", case=False).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--dns-threats", nargs="+", required=True)
    ap.add_argument("--dgta", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_v2", "external"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lab = pd.read_csv(a.csv, header=None, names=["label", "family", "domain"], dtype=str, keep_default_na=False)
    names = domains_from_csv(a.csv)
    assert names == lab["domain"].tolist(), "the CSV column finder did not pick the domain column"
    t = time.time()
    r = Detector(os.path.join(HERE, "..", "artifacts_v2")).classify(names)
    secs = time.time() - t
    r["label"], r["family"] = lab["label"].values, lab["family"].values

    # what the model could have seen: our full cleaned data, and its actual training split
    df = train_v2.load(a)
    tr, _, _ = prep.split(train_v2.subset(df, 1.0), seed=0, test=0.15, val=0.10)
    name, text = r["domain"].map(prep.clean), None
    text = name.map(prep.model_text)
    r["in_training"] = name.isin(set(tr["name"])) | text.isin(set(tr["text"]))
    r["in_our_data"] = name.isin(set(df["name"])) | text.isin(set(df["text"]))
    known = set(df["family"].str.replace("dnsthreats_", "", regex=False))
    r["family_known"] = r["family"].isin(known)

    dga = r[r.label == "dga"]
    out = {"seconds_to_classify": round(secs, 1),
           "all": summary(r),
           "not_in_training": summary(r[~r.in_training]),
           "not_in_our_data": summary(r[~r.in_our_data]),
           "share_in_training": round(float(r.in_training.mean()), 4),
           "share_in_our_data": round(float(r.in_our_data.mean()), 4),
           "families_known": sorted(dga.loc[dga.family_known, "family"].unique()),
           "families_unknown": sorted(dga.loc[~dga.family_known, "family"].unique()),
           "dga_known_families": summary(r[(r.label == "dga") & r.family_known]),
           "dga_unknown_families": summary(r[(r.label == "dga") & ~r.family_known]),
           "confusion": pd.crosstab(r.label, r.verdict).to_dict()}
    fam = dga.groupby("family")["verdict"].value_counts(normalize=True).unstack(fill_value=0).round(4)
    fam["names"] = dga.groupby("family").size()
    fam["family_known"] = fam.index.isin(known)
    fam.sort_values("normal", ascending=False).to_csv(os.path.join(a.out, "per_family.csv"))
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
