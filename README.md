# TriDrift-ORAN

Code and results for the paper **"Not All Drift Is an Attack: Deciding When to Re-adapt Intrusion Detectors in O-RAN with Few Labels"**, submitted to SBRC 2027.

TriDrift is a post-detection policy for anomaly-based IDS on O-RAN RAN KPIs. Each time a drift detector fires, it characterizes the change and decides whether to re-adapt the normality profile, raise an alert, or query an analyst for a few labels.

## Repository contents

All code and results are in [`codigo/`](codigo/).

| File | Purpose |
|---|---|
| `prep.py` | Reads the dataset CSV, removes constant features, writes `oi.parquet` |
| `streams.py` | Builds KPI streams with benign and malicious drift; calibration/test session split |
| `sim.py` | Normality profile, change characterization (8 signals), decision policy, and baselines |
| `calib.py` | Calibration streams (seeds 100–139); trains the characterization classifier (`clf.pkl`) |
| `run_all.py` | Test streams (seeds 0–29): all methods and label budgets, and the three drift detectors |
| `analysis.py` | Friedman/Nemenyi, Wilcoxon tests, and AUC on the test events |
| `extras.py` | Additional analyses: transition counts, signal ablation and weights, policy sensitivity, TPR by attack type, characterization latency, and the stress test with strong benign drift |
| `figs_en.py` | Figures of the paper |
| `*.csv` | Raw results used in the paper (see below) |

## Requirements

Python 3.13 with the versions used for the paper:

```
pip install river==0.27.0 pandas==3.0.5 numpy==2.5.3 scikit-learn==1.9.1 scipy==1.18.1 matplotlib==3.11.2 pyarrow==27.0.0
```

Other versions may give slightly different numbers.

## Data

We use the public OpenIreland O-RAN dataset (Xavier et al., *Computer Networks* 253, 2024):

- RAN Performance measurements for security threats, Mendeley Data, V1, DOI [10.17632/t2rzh9y4mp.1](https://doi.org/10.17632/t2rzh9y4mp.1)

Download `dtst.csv` and place it in `codigo/` (or pass its path to `prep.py`). The dataset is not redistributed here.

## Reproducing the results

Run from inside `codigo/`, in this order:

```
python prep.py [path/to/dtst.csv]   # -> oi.parquet
python calib.py                     # -> clf.pkl, calib_events.csv
python run_all.py                   # -> results.csv, detectors.csv
python analysis.py                  # -> ranks.csv, friedman.csv, test_events.csv
python extras.py                    # -> x_*.csv
python figs_en.py                   # -> fig_budget_en.pdf, fig_cd_en.pdf, fig_exemplo_en.pdf
```

All random seeds are fixed. `run_all.py` and `extras.py` use 2 worker processes.

## Results files and paper sections

| File | Paper |
|---|---|
| `detectors.csv`, `x_transitions.csv` | Table 1 (RQ1: detectors and transitions) |
| `test_events.csv` | Table 2 (RQ2: characterization decisions) |
| `x_ablation.csv`, `x_coefs.csv`, `x_sensitivity.csv` | Table 3 (ablation and policy sensitivity) |
| `results.csv` | Table 4 and Figures 3–4 (RQ3: main results) |
| `x_tpr_by_attack.csv` | Detection rate by attack type (RQ3) |
| `x_stress.csv` | Stress test with strong benign drift (RQ3) |
| `x_char_ms.csv` | Characterization latency (RQ4) |
| `calib_events.csv` | Calibration events used to train the classifier |
