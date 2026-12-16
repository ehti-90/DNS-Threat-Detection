# Detecting DNS Tunneling and DGA Domains with Machine Learning

CS351 Artificial Intelligence project. Ehtisham Hassan (2024152), Ahmed Ali Khan (2024063), Hamza Mehboob (2024392).

The system reads a domain name and labels it **normal**, **DGA** (made by a malware domain generation algorithm), **tunneling** (data hidden in DNS queries) or **uncertain** (needs a person to check).

## How the v2 detector decides

1. **Known domain.** If the registered domain is in the allowlist (1.66 million domains seen as normal in the training data, minus any domain ever seen in malicious traffic), the answer is **normal**.
2. **Model.** A gradient-boosting model on 13 hand-made features and a character-level 1D-CNN each score the name. Their weighted average (CNN weight 0.9, chosen on validation data) gives a malicious score from 0 to 1:
   - score ≤ 0.218 → **normal**
   - score ≥ 0.821 → **DGA** or **tunneling**, whichever is more likely
   - in between → **uncertain**
3. **Behaviour** (lists and PCAP files only). If one parent domain receives 10 or more distinct subdomains with a median length of at least 20 that the model mostly finds suspicious, every name under it is **tunneling**.

The model never sees the TLD, and for names with a subdomain the parent domain is replaced by `~`. For example, `abc123.evil.com` becomes `abc123.~`. This stops it from simply memorising which domains are bad.

## Results (held-out test set, 87,000 names from both datasets)

| | Value |
| --- | --- |
| Macro F1 (always picking a class) | **0.958** |
| ROC-AUC (one-vs-rest macro) | 0.992 |
| Tunneling recall | 0.998 |
| Names labelled uncertain | 10.0% |
| Normal names flagged (false-positive rate) | **0.98%** |
| Malicious names called normal (false-negative rate) | **2.96%** |
| Accuracy on names given a firm answer | **97.7%** |

You can trade fewer "uncertain" answers for more errors, or the reverse. `results_v2/threshold_tradeoff.csv` lists every option tested. For example, accepting 21% uncertain gives a 0.21% false-positive rate and a 1.05% false-negative rate. Settings: `artifacts_v2/config.json` (`low`, `high`).

**Known weak spots**
- **Word-based DGAs** (suppobox, matsnu, pizd, gozi, nymaim) look like real words. They mostly end up uncertain or missed.
- **A single short hex query** such as `4a6f686e20446f65.t.example.com` looks like an ordinary CDN token, so it is called normal. Long encoded queries are caught, and so are bursts of them to one parent.
- The model reads names only. It does not use traffic volume or timing.

Full numbers: `results_v2/metrics.json`. Errors to inspect: `results_v2/errors_test.csv`. Per-family results: `results_v2/per_family_test.csv`.

## Folder layout

```
app.py                    Streamlit demo (single domain, list upload, PCAP)
src/detector.py           v2 detector: ensemble, uncertain band, allowlist, behaviour check
src/train_v2.py           trains and evaluates v2 on both datasets combined
src/predict.py            command line; reads DNS queries from PCAP
src/features.py           name parsing, masking, hand-made features
src/prep.py               loading, cleaning, labels, grouped split
src/models.py             rule baseline, Logistic Regression, Random Forest, 1D-CNN
src/run_experiments.py    original research experiments (v1)
artifacts_v2/             v2 detector used by the demo
results_v2/               v2 evaluation
artifacts/, results/      original v1 models and experiment results
```

## Setup (Windows, PowerShell)

Python 3.10–3.12, CPU only. Run these from the `dnsdetect` folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, use `python3 -m venv .venv` and `source .venv/bin/activate`.

## Run the demo

On Windows, double-click `run_demo.bat`. On first run it sets up `.venv` if needed. It then starts the demo and opens http://localhost:8501 in your browser once the models have loaded. Close its window to stop the demo.

Or start it by hand:

```powershell
streamlit run app.py                 # or: python -m streamlit run app.py
python src\predict.py google.com xjw9qkzpl3vb.ru r30995.tunnel.tuns.org
```

The trained detector is already in `artifacts_v2\`, so you do not need to retrain.

## Data and retraining

Download the datasets yourself (we only cite them; we don't share copies) and put them in `data\`:

1. DNS Threats Dataset (Palau et al.): https://doi.org/10.5281/zenodo.6508640. Files: `train_combined_multiclass.csv.gz` and `test_combined_multiclass.csv.gz`.
2. DGTA-BENCH (Bubnov): https://doi.org/10.17632/2wzf9bz7xr.1. File: `gta-v1.parquet`, inside `2wzf9bz7xr-1.zip`.

```powershell
Expand-Archive 2wzf9bz7xr-1.zip -DestinationPath data\dgta_raw
Move-Item data\dgta_raw\2wzf9bz7xr-1\gta-v1.parquet data\

python src\train_v2.py --dns-threats data\train_combined_multiclass.csv.gz data\test_combined_multiclass.csv.gz --dgta data\gta-v1.parquet
```

Training takes about 20 minutes on a CPU. Add `--scale 0.05 --epochs 2` for a quick check. Note that the quick check overwrites `artifacts_v2\`.

## Original research experiments (v1)

`src/run_experiments.py` runs the original study. It trains separately on each dataset and tests unseen malware families (leave-one-family-out), cross-dataset transfer and realistic 99%-normal traffic. Its results are in `results/` and its models in `artifacts/`.

```powershell
python src\run_experiments.py --dns-threats data\train_combined_multiclass.csv.gz data\test_combined_multiclass.csv.gz --dgta data\gta-v1.parquet --per-class 40000
python src\summarise.py
```

## Limitations

- The models use only the domain name, not traffic volume or timing. The behaviour check covers only bursts within one uploaded list or PCAP.
- The system only raises alerts; it does not block anything.
- Word-based DGAs remain the hardest class.
- All results come from two public datasets. Accuracy on your own network may differ, so check the alerts on local traffic before relying on them.
- Any PCAP used in the demo is an example only and is never used for accuracy numbers.
