# Comercia Fraud Detection — Code

## Requirements

- Python 3.11 or higher
- All dependencies listed in `requirements.txt`

## Setup

1. Clone this repo
2. Create a `data/` folder inside the repo root
3. Place the three raw data files inside `data/`:
   - `OPERACIONES__MIT_y_MOTO.csv`
   - `OPERACIONES_DENEGADAS_MIT_y_MOTO.csv`
   - `INFORMACION_COMERCIOS.csv`
4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## How to run

Run the two scripts in order:

**Step 1 — Merge and feature engineering**
```
python phase1_merge_annotated.py
```
Reads the three raw CSVs from `data/`, builds the full feature table, and saves `merged_features_v2.csv` to the repo root. Also produces `merge_audit_log.txt` with a timestamped log of every step and quality check.

**Step 2 — Train the fraud model**
```
python fraud_model_pipeline.py
```
Reads `merged_features_v2.csv` and trains a LightGBM model. Outputs saved to the repo root:
- `fraud_model_lgbm.pkl` — trained model and optimal threshold
- `fraud_encoders.pkl` — fitted encoders and scalers
- `results_table.csv` — full metric comparison
- `confusion_matrix.png`, `pr_curve.png`, `threshold_sensitivity.png`, `feature_importance.png` — charts
- `business_impact_summary.txt` — plain-language business KPIs
