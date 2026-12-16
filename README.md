# Detecting DNS Tunneling and DGA Domains with Machine Learning

CS351 Artificial Intelligence project. Ehtisham Hassan (2024152), Ahmed Ali Khan (2024063), Hamza Mehboob (2024392).

The system reads a domain name and labels it **normal**, **DGA** or **tunneling**. It also tests whether the models still work on malware families and tunneling tools they never saw during training.

## Folder layout

```
app.py                    Streamlit demo (single domain, list upload, PCAP)
src/features.py           name parsing, masking, hand-made features
src/prep.py               loading, cleaning, labels, balanced subset, grouped split
src/models.py             rule baseline, Logistic Regression, Random Forest, 1D-CNN
src/run_experiments.py    runs every test and writes results/
src/predict.py            loads saved models; reads DNS queries from PCAP
results/                  results.json, log.txt, CSV tables, figures
artifacts/                saved models used by the demo
```

## Setup

Python 3.10–3.12, CPU only. On Windows (PowerShell), from the `dnsdetect` folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux / macOS use `python3 -m venv .venv` and `source .venv/bin/activate`.

## Data

Download the datasets yourself (we only cite them; we don't share copies):

1. DNS Threats Dataset (Palau et al.): https://doi.org/10.5281/zenodo.6508640. Files: `train_combined_multiclass.csv.gz`, `test_combined_multiclass.csv.gz`.
2. DGTA-BENCH (Bubnov): https://doi.org/10.17632/2wzf9bz7xr.1 (`2wzf9bz7xr-1.zip`, which contains `gta-v1.parquet`).

Put them in `data/`. On Windows you can unzip DGTA-BENCH with:

```powershell
Expand-Archive 2wzf9bz7xr-1.zip -DestinationPath data\dgta_raw
Move-Item data\dgta_raw\2wzf9bz7xr-1\gta-v1.parquet data\
```

## Run

Always run from the `dnsdetect` folder (the scripts write to `results\` and `artifacts\` relative to it). The commands are the same in PowerShell and cmd:

```powershell
python src\run_experiments.py --dns-threats data\train_combined_multiclass.csv.gz data\test_combined_multiclass.csv.gz --dgta data\gta-v1.parquet --per-class 40000
python src\summarise.py        # prints the key numbers
streamlit run app.py           # demo (uses the models already saved in artifacts\)
```

For a quick check that everything works (a few minutes), add `--per-class 3000 --epochs 2`. Note that this overwrites `results\` and `artifacts\`, so re-run the full command afterwards.

The full run takes about 20 minutes on a 2-core CPU. The saved models in `artifacts/` are already trained on DGTA-BENCH, so the demo works without re-running.

Quick test from the command line:

```powershell
python src\predict.py google.com xjw9qkzpl3vb.ru 4a6f686e20446f65.t.example.com
```

If `streamlit` is not found, use `python -m streamlit run app.py`.

## Main design choices

- **No shortcuts.** The models never see the TLD. When a name has a subdomain, the parent domain is replaced by `~`. For example, `4a6f686e.evil.com` becomes `4a6f686e.~`. Without this, a model could learn "ends in evil.com = tunneling".
- **Grouped split.** Normal names are split by registered domain, so `www.x.com` and `mail.x.com` never end up on both sides. Malicious names are split by their masked text.
- **Duplicates.** Duplicates are removed within each dataset. For the cross-dataset test, any name or masked text that appears in both datasets is also removed.
- **Realistic test.** As well as the balanced test, we test at 99% normal and 1% malicious. We report precision at fixed false-positive rates (0.1% and 1%, set on the validation set), and the false-positive rate on "hard" normal names (with a subdomain, or 20+ characters long).
- **Shortcut check.** We record how many parent domains the tunneling data uses, and how well a single feature (has a subdomain / length) can classify on its own.
- **Leave-one-family-out.** The Random Forest is tested on every family with 200 or more samples. The CNN is tested on about 10 chosen families, including word-based DGAs and every tunneling tool. Only datasets that include family or tool names support this test.
- **Repeats.** Logistic Regression, Random Forest and CNN are each run with 3 seeds, reported as mean ± std.

## Main results (macro F1, mean of 3 seeds)

| Dataset | Rule (binary F1) | Logistic Regression | Random Forest | 1D-CNN |
| --- | --- | --- | --- | --- |
| DGTA-BENCH | 0.810 | 0.874 | 0.907 | 0.917 |
| DNS Threats | 0.738 | 0.802 | 0.931 | 0.950 |

Unseen families (DGTA-BENCH): the Random Forest flags 71.6% of a held-out family on average. Word-based DGAs drop to 1-4%.
Cross-dataset: DGTA-BENCH -> DNS Threats macro F1 0.60 (tunneling recall 6%); DNS Threats -> DGTA-BENCH 0.80.
See the project report and `results/` for the full numbers.

## Limitations

- The models use only the domain name, not traffic volume or timing.
- Word-based DGAs are the hardest class to detect.
- The system only raises alerts; it doesn't block anything.
- Any PCAP used in the demo is an example only, and is never used for accuracy numbers.
