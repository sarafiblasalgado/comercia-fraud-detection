# Comercia Fraud Detection — Code

## Requirements

- Python 3.11 or higher
- All dependencies listed in `requirements.txt`

## Folder structure

```
capstone_fraud_detection/
├── data/                          # Symlinks to raw/ files (used by scripts)
├── raw/                           # Raw CSV files (not committed to git)
│   ├── A.OPERACIONES__MIT_y_MOTO.csv
│   ├── B.OPERACIONES_DENEGADAS_MIT_y_MOTO_1.csv
│   ├── B.OPERACIONES_DENEGADAS_MIT_y_MOTO_2.csv
│   └── C.INFORMACION_COMERCIOS_new.csv
├── outputs/
│   ├── features/                  # merged_features_v2.csv, merchant_features.csv
│   ├── models/                    # .pkl and .pt model artifacts
│   ├── results/                   # CSV metric tables + business impact summaries
│   └── charts/
│       ├── lgbm/                  # LightGBM charts
│       └── merchant_nn/           # Neural network charts
├── phase1_merge_annotated.py      # Step 1 — merge + feature engineering
├── fraud_model_pipeline.py        # Step 2 — LightGBM transaction model
├── merchant_nn_pipeline.py        # Step 3 — PyTorch merchant-level NN
└── requirements.txt
```

## Setup

1. Clone this repo
2. Place the four raw data files inside `raw/`:
   - `A.OPERACIONES__MIT_y_MOTO.csv`
   - `B.OPERACIONES_DENEGADAS_MIT_y_MOTO_1.csv`
   - `B.OPERACIONES_DENEGADAS_MIT_y_MOTO_2.csv`
   - `C.INFORMACION_COMERCIOS_new.csv`
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## How to run

Run the three scripts in order:

**Step 1 — Merge and feature engineering**
```
python phase1_merge_annotated.py
```
Reads the raw CSVs from `data/` (symlinks into `raw/`), builds the full feature table, and saves to `outputs/features/`:
- `merged_features_v2.csv` — 1.75M transactions × 46 features
- `merge_audit_log.txt` — timestamped log of every step and quality check

**Step 2 — Train the transaction-level model (LightGBM)**
```
python fraud_model_pipeline.py
```
Reads `outputs/features/merged_features_v2.csv` and trains a LightGBM model. Outputs:
- `outputs/models/fraud_model_lgbm.pkl` — trained model and optimal threshold
- `outputs/models/fraud_encoders.pkl` — fitted encoders and scalers
- `outputs/results/results_table.csv` — full metric comparison
- `outputs/results/business_impact_summary.txt` — plain-language business KPIs
- `outputs/charts/lgbm/` — confusion matrix, PR curve, threshold sensitivity, feature importance

**Step 3 — Train the merchant-level model (Neural Network)**
```
python merchant_nn_pipeline.py
```
Reads `outputs/features/merged_features_v2.csv`, aggregates to merchant level, and trains a PyTorch MLP. Outputs:
- `outputs/features/merchant_features.csv` — merchant-level feature table
- `outputs/models/merchant_nn_model.pt` — trained PyTorch model weights + config
- `outputs/models/merchant_nn_encoders.pkl` — fitted encoders and scaler
- `outputs/models/merchant_nn_temperature.pt` — temperature scaling parameter
- `outputs/results/merchant_results_table.csv` — full metric comparison
- `outputs/results/merchant_cv_results.csv` — 5-fold cross-validation metrics
- `outputs/results/merchant_business_impact_summary.txt` — plain-language business KPIs
- `outputs/charts/merchant_nn/` — confusion matrix, PR curve, threshold sensitivity, feature importance, training curve, calibration curve, CV metrics
