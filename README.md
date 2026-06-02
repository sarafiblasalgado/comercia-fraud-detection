# Comercia Fraud Detection

Two-tier fraud detection system for MIT/MOTO card transactions.

- **Tier 1 — CatBoost + Ensemble** (transaction-level): 2,592 trees, AUC-ROC **0.933**, precision **8.3%** — at break-even
- **Tier 2 — MLP Neural Network** (merchant-level): net benefit **€908,500**, CV precision 57.4%

For full methodology and results see [`REPORT.md`](REPORT.md).  
For the 2-page executive summary see [`SUMMARY_REPORT.md`](SUMMARY_REPORT.md) / [`SUMMARY_REPORT.pdf`](SUMMARY_REPORT.pdf).  
For the data leakage audit see [`LEAKAGE_AUDIT.md`](LEAKAGE_AUDIT.md).

---

## Requirements

```
pip install -r requirements.txt
```

---

## Data

Place all raw files inside `data/`. Scripts auto-discover them via glob patterns.

**Transactions (A.):**
```
A.OPERACIONES__MIT_y_MOTO_1.csv   # Mar 2025 – Jul 2025
A.OPERACIONES__MIT_y_MOTO_2.csv   # Jul 2025 – Oct 2025
A.OPERACIONES__MIT_y_MOTO_3.csv   # Oct 2025 – Dec 2025
A.OPERACIONES__MIT_y_MOTO_4.csv   # Dec 2025 – Jan 2026
A.OPERACIONES__MIT_y_MOTO_5.csv   # Jan 2026 – Feb 2026
OPERACIONES__MIT_y_MOTO_Marzo2026.csv
```

**Denied transactions (B.):**
```
B.OPERACIONES_DENEGADAS_MIT_y_MOTO_1.csv
B.OPERACIONES_DENEGADAS_MIT_y_MOTO_2.csv
OPERACIONES_DENEGADAS_MIT_y_MOTO_Marzo2026.csv
```

**Merchant master (C.):**
```
C.INFORMACION_COMERCIOS_new.csv   # 34,923 merchants
```

---

## Folder Structure

```
capstone_fraud_detection/
├── data/                              # Raw CSV files (not committed to git)
├── outputs/
│   ├── features/
│   │   ├── merged_features_v2.csv     # 9.9M rows × 65 cols  (phase 1, +windowed denial)
│   │   ├── merged_features_v3.csv     # 9.9M rows × 71 cols  (phase 2, +graph features)
│   │   ├── merchant_features.csv
│   │   └── merchant_nn_scores.csv
│   ├── models/
│   │   ├── catboost_model.pkl         # CatBoost ensemble (main + non-spike) + threshold
│   │   ├── catboost_calibration.pkl   # Isotonic calibration + prior shift
│   │   ├── fraud_model_lgbm.pkl       # LightGBM fallback model
│   │   ├── fraud_encoders.pkl
│   │   ├── lgbm_calibration.pkl
│   │   ├── merchant_nn_model.pt
│   │   ├── merchant_nn_encoders.pkl
│   │   └── merchant_nn_temperature.pt
│   ├── results/
│   │   ├── business_impact_summary.txt
│   │   ├── merchant_business_impact_summary.txt
│   │   ├── expanding_window_cv.csv
│   │   └── two_tier_results.csv
│   └── charts/
│       ├── lgbm/
│       ├── catboost/
│       └── merchant_nn/
├── phase1_merge_annotated.py          # Merge + 65 features (incl. windowed denial)
├── phase2_graph_features.py           # 6 graph features → merged_features_v3.csv
├── fraud_model_pipeline.py            # LightGBM + ensemble + monotone constraints
├── catboost_pipeline.py               # CatBoost (primary transaction model)
├── merchant_nn_pipeline.py            # PyTorch MLP merchant model
├── expanding_window_cv.py             # 8-fold honest temporal CV
├── two_tier_scoring.py                # Two-tier merchant filter sweep
├── REPORT.md                          # Full technical report
├── SUMMARY_REPORT.md / .pdf          # 2-page executive summary
├── LEAKAGE_AUDIT.md                   # Data leakage audit
└── requirements.txt
```

---

## How to Run

```bash
python phase1_merge_annotated.py    # ~10 min
python phase2_graph_features.py     # ~3 min
python fraud_model_pipeline.py      # ~5 min  (LightGBM)
python catboost_pipeline.py         # ~4-5 hrs (CatBoost — leave overnight)
python merchant_nn_pipeline.py      # ~15 min  (uses CatBoost feedback)
```

Optional:
```bash
python expanding_window_cv.py       # 8-fold temporal CV
python two_tier_scoring.py          # Merchant NN filter sweep
```

---

## Results at a Glance

### Transaction Model — CatBoost (Primary)

| Metric | Value |
|---|---|
| Test AUC-ROC | **0.933** |
| Test Precision | **8.3%** ← at break-even (8.3%) |
| Test Recall | 2.2% |
| Trees (main / non-spike) | 2,592 / 2,052 |
| Net benefit | **€0** (break-even) |

### Transaction Model — LightGBM (Higher Recall Alternative)

| Metric | Value |
|---|---|
| Test AUC-ROC | 0.883 |
| Test Precision | 3.6% |
| Test Recall | 26.2% |
| Net benefit | ~−€62K |

### Merchant Model — MLP Neural Network

| Metric | CV (5-fold) | Calibration set¹ |
|---|---|---|
| AUC-PR | 0.897 ± 0.026 | 0.824 |
| Precision | **57.4% ± 12.2%** | 70.0% |
| Recall | 92.6% ± 3.6% | 80.6% |
| **Net benefit** | — | **€908,500** |

¹ *Calibration set used for temperature scaling tuning — CV precision (57.4%) is the honest out-of-sample estimate.*

---

## Important Notes

- `OPE_ID` is **not a unique transaction identifier** — it is a cycling counter.
- The **Oct–Nov 2025 fraud spike** (50.7% of all training fraud) is the dominant data characteristic. The CatBoost model's ordered boosting directly addresses this temporal shift.
- **CatBoost** uses native categorical handling (no LOO/OHE) — `SECTOR`, `PAIS_EMISOR`, `LOCALIDAD`, `SEGMENTO`, `MARCA_TARJETA`, `DIVISA` are passed directly.
- **Denial features** are computed temporally via `merge_asof` (only pre-transaction denials count). Three windowed features added: `pan_denial_count_7d`, `pan_denial_count_30d`, `merchant_denial_count_30d`.
- The transaction model reads **`merged_features_v2.csv`**; the merchant model reads **`merged_features_v3.csv`** (includes graph features).
- The merchant NN Step 2 uses **CatBoost predictions** as feedback features (not LightGBM), since CatBoost is the primary model.
