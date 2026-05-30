# Comercia Fraud Detection

Two-tier fraud detection system for MIT/MOTO card transactions.

- **Tier 1 — LightGBM** (transaction-level): ranks 9.9M transactions by fraud risk, AUC-ROC 0.871
- **Tier 2 — MLP Neural Network** (merchant-level): classifies high-risk merchants, net benefit **€864,500**

For full methodology, model details and results see [`REPORT.md`](REPORT.md).

---

## Requirements

Python 3.11+ and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

---

## Data

Place all raw files inside `data/`. The scripts auto-discover them via glob patterns.

**Transactions (A.):**
```
data/
├── A.OPERACIONES__MIT_y_MOTO_1.csv   # Mar 2025 – Jul 2025
├── A.OPERACIONES__MIT_y_MOTO_2.csv   # Jul 2025 – Oct 2025
├── A.OPERACIONES__MIT_y_MOTO_3.csv   # Oct 2025 – Dec 2025
├── A.OPERACIONES__MIT_y_MOTO_4.csv   # Dec 2025 – Jan 2026
├── A.OPERACIONES__MIT_y_MOTO_5.csv   # Jan 2026 – Feb 2026
└── OPERACIONES__MIT_y_MOTO_Marzo2026.csv  # Mar 2026 (new monthly format)
```

**Denied transactions (B.):**
```
├── B.OPERACIONES_DENEGADAS_MIT_y_MOTO_1.csv
├── B.OPERACIONES_DENEGADAS_MIT_y_MOTO_2.csv
└── OPERACIONES_DENEGADAS_MIT_y_MOTO_Marzo2026.csv
```

**Merchant master (C.):**
```
└── C.INFORMACION_COMERCIOS_new.csv   # 34,923 merchants — use this, not the smaller _q1 file
```

> **Adding future months:** New monthly files (e.g., `OPERACIONES__MIT_y_MOTO_Abril2026.csv`) must be added explicitly to the glob list in `phase1_merge_annotated.py` line 91, alongside the `Marzo2026` entry.

---

## Folder Structure

```
capstone_fraud_detection/
├── data/                              # Raw CSV files (not committed to git)
├── outputs/
│   ├── features/
│   │   ├── merged_features_v2.csv     # 9.9M rows × 58 cols  (phase 1 output)
│   │   ├── merged_features_v3.csv     # 9.9M rows × 64 cols  (phase 2 output, +6 graph features)
│   │   ├── merchant_features.csv      # 36,163 merchants × 44 cols
│   │   └── merchant_nn_scores.csv     # Per-merchant calibrated risk score
│   ├── models/
│   │   ├── fraud_model_lgbm.pkl       # LightGBM model + threshold
│   │   ├── fraud_encoders.pkl         # LOO encoder, OHE, feature list, top_divisa
│   │   ├── lgbm_calibration.pkl       # Isotonic calibration + prior log-odds shift
│   │   ├── merchant_nn_model.pt       # MLP weights
│   │   ├── merchant_nn_encoders.pkl   # Merchant model encoders + scaler
│   │   └── merchant_nn_temperature.pt # Temperature scaling parameter
│   ├── results/
│   │   ├── business_impact_summary.txt
│   │   ├── merchant_business_impact_summary.txt
│   │   ├── expanding_window_cv.csv    # Month-by-month CV results
│   │   └── two_tier_results.csv       # Two-tier threshold sweep
│   └── charts/
│       ├── lgbm/                      # Transaction model charts
│       └── merchant_nn/               # Merchant model charts
├── phase1_merge_annotated.py          # Merge + 58 features → merged_features_v2.csv
├── phase2_graph_features.py           # 6 graph features → merged_features_v3.csv
├── fraud_model_pipeline.py            # LightGBM transaction model
├── merchant_nn_pipeline.py            # PyTorch MLP merchant model
├── expanding_window_cv.py             # Month-by-month expanding window evaluation
├── two_tier_scoring.py                # Two-tier (merchant filter → LightGBM) sweep
├── REPORT.md                          # Full technical report
└── requirements.txt
```

---

## How to Run

Run scripts in this exact order — each step depends on the previous one's output.

### Step 1 — Merge + Feature Engineering

```bash
python phase1_merge_annotated.py
```

Reads all raw CSVs from `data/`, merges transactions with merchant master and denial statistics, engineers 58 features (leakage-safe historical aggregates, velocity, behavioural drift, graph proximity, anomaly score), and runs 6 quality gates.

**Output:** `outputs/features/merged_features_v2.csv` — 9,926,945 rows × 58 cols

### Step 2 — Graph Features

```bash
python phase2_graph_features.py
```

Builds a PAN↔merchant bipartite graph from training data only (no target leakage) and adds 6 structural features: degree centrality, connected component size, and HITS authority/hub scores.

**Output:** `outputs/features/merged_features_v3.csv` — 9,926,945 rows × 64 cols

### Step 3 — LightGBM Transaction Model

```bash
python fraud_model_pipeline.py
```

Trains LightGBM on `merged_features_v2.csv` (87 features after encoding) with a 70/15/15 chronological split. Applies isotonic calibration, Bayesian prior adjustment, and profit-optimised threshold selection.

**Key outputs:**
- `outputs/models/fraud_model_lgbm.pkl` — model + threshold
- `outputs/models/fraud_encoders.pkl` — LOO encoder, OHE, feature list
- `outputs/models/lgbm_calibration.pkl` — isotonic calibrator + prior shift
- `outputs/results/business_impact_summary.txt`
- `outputs/charts/lgbm/` — 5 charts

### Step 4 — Merchant Neural Network

```bash
python merchant_nn_pipeline.py
```

Reads `merged_features_v3.csv`, aggregates to merchant level (36,163 merchants), adds 4 LightGBM-derived feedback features, and trains a PyTorch MLP with temperature scaling calibration.

> **Must run after Step 3** — the merchant model uses LightGBM scores (`lgbm_prob_mean/max/std/pct_flagged`) as input features.

**Key outputs:**
- `outputs/features/merchant_nn_scores.csv` — calibrated risk score per merchant
- `outputs/models/merchant_nn_model.pt`
- `outputs/results/merchant_business_impact_summary.txt`
- `outputs/charts/merchant_nn/` — 7 charts

### Optional — Expanding Window CV

```bash
python expanding_window_cv.py
```

Trains 8 models (one per calendar month from Jul 2025 → Feb 2026), each on an expanding training window. Shows how performance changes as the Oct–Nov fraud spike enters training and validation. Produces `outputs/results/expanding_window_cv.csv` and a summary chart.

### Optional — Two-Tier Architecture

```bash
python two_tier_scoring.py
```

Sweeps 8 merchant NN thresholds (0.50 → 0.95). For each, scores only transactions at flagged merchants using the LightGBM model and reports precision, recall and net benefit vs the single-tier baseline.

---

## Results at a Glance

### Transaction Model (LightGBM)

| Metric | Value |
|---|---|
| Test AUC-ROC | **0.871** |
| CV AUC-ROC | 0.881 ± 0.033 |
| Test Recall | 18.2% |
| Test Precision | 2.7% |
| Top-1000 alerts | 28 frauds found |

### Merchant Model (MLP Neural Network)

| Metric | Value |
|---|---|
| CV AUC-PR | 0.838 ± 0.056 |
| Calibration Precision | **73.8%** |
| Calibration Recall | 76.0% |
| **Net benefit** | **€864,500** |

---

## Important Notes

- `OPE_ID` is **not a unique transaction identifier** — it is a cycling counter. Use row position after chronological sort as the row key.
- The **Oct–Nov 2025 fraud spike** (50.7% of all training fraud) is the dominant data characteristic affecting model behaviour. See `REPORT.md` Section 9 for a full analysis.
- The transaction model reads **`merged_features_v2.csv`** (no graph features — graph features cause early-stopping collapse in LightGBM due to extreme value distributions).
- The merchant model reads **`merged_features_v3.csv`** (with graph features — they add +20pp precision).
