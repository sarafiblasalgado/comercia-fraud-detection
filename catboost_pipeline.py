"""
catboost_pipeline.py
====================
CatBoost alternative to the LightGBM transaction model.

Key differences vs LightGBM:
  - Native categorical feature handling (no LOO/OHE needed) — CatBoost uses
    ordered target statistics internally, reducing target leakage.
  - Level-wise (symmetric) tree growth — more regularised, less prone to
    overfitting spike patterns.
  - Ordered boosting — computes residuals on held-out permutations, which
    directly addresses the temporal distribution shift from the Oct-Nov spike.
  - Same 80/10/10 chronological split, monotone constraints, profit threshold.

Run:  python catboost_pipeline.py
"""

import os, time, warnings, re
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit as sp_logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, average_precision_score,
    recall_score, precision_score, f1_score,
)
from catboost import CatBoostClassifier, Pool
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SCRIPT_DIR   = Path(__file__).parent
DATA_PATH    = str(SCRIPT_DIR / "outputs" / "features" / "merged_features_v2.csv")
OUT_MODELS   = SCRIPT_DIR / "outputs" / "models"
OUT_CHARTS   = SCRIPT_DIR / "outputs" / "charts" / "catboost"
OUT_RESULTS  = SCRIPT_DIR / "outputs" / "results"
for d in (OUT_MODELS, OUT_CHARTS, OUT_RESULTS):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED  = 42
TARGET       = "IND_FRAUDE"
DATE_COL     = "FECHA_DT"
DROP_COLS    = ["OPE_ID", "FUC_NORM", "PAN"]

# 80/10/10 chronological split (same as fraud_model_pipeline.py)
TRAIN_SIZE   = 0.80
VAL_SIZE     = 0.10

# Categorical columns — passed natively to CatBoost, no encoding needed
CAT_COLS     = ["SECTOR", "PAIS_EMISOR", "LOCALIDAD", "SEGMENTO", "MARCA_TARJETA", "DIVISA"]

BINARY_COLS  = [
    "is_negative_amount", "has_fx_discrepancy", "is_mit", "is_moto",
    "is_weekend", "is_night", "is_foreign_issuer", "is_non_eea_issuer",
    "is_non_euro", "IS_MERCHANT_UNKNOWN", "merchant_has_denials",
    "is_debit", "is_round_amount", "pan_has_denial",
]

# Monotone constraints (same logic as LightGBM version)
MONOTONE_MAP = {
    "pan_denial_count":          1,
    "pan_has_denial":            1,
    "pan_denial_unique_merch":   1,
    "pan_denial_amt_mean":       1,
    "merchant_denial_count":     1,
    "merchant_has_denials":      1,
    "merchant_fraud_rate_hist":  1,
    "pan_tx_count_1d":           1,
    "pan_tx_count_7d":           1,
    "pan_tx_count_30d":          1,
    "pan_tx_count_hist":          1,
    "pan_denial_count_7d":        1,   # recent denial acceleration
    "pan_denial_count_30d":       1,
    "merchant_denial_count_30d":  1,
    "is_mit":                     1,
    "is_moto":                   1,
    "is_foreign_issuer":         1,
    "is_non_eea_issuer":         1,
    "merchant_unique_pan_rate_hist": 1,
}


def fb_score(y_true, y_prob, threshold, beta=2.0):
    yp = (y_prob >= threshold).astype(int)
    p  = precision_score(y_true, yp, zero_division=0)
    r  = recall_score(y_true, yp, zero_division=0)
    if p + r == 0: return 0.0
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r)

def net_benefit(tp, fp, fraud_val=180.0, alert_cost=2.49):  # €2.49 confirmed by Comercia
    return tp * fraud_val - (tp + fp) * alert_cost

def evaluate(y_true, y_prob, threshold, label=""):
    yp = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
    rec  = recall_score(y_true, yp, zero_division=0)
    prec = precision_score(y_true, yp, zero_division=0)
    f2   = fb_score(y_true, y_prob, threshold)
    ap   = average_precision_score(y_true, y_prob)
    auc  = roc_auc_score(y_true, y_prob)
    nb   = net_benefit(int(tp), int(fp))
    print(f"\n{'─'*55}\n  {label}  |  threshold={threshold:.4f}\n{'─'*55}")
    print(f"  Recall: {rec:.4f}   Precision: {prec:.4f}")
    print(f"  F2:     {f2:.4f}   AUC-ROC:   {auc:.4f}")
    print(f"  AUC-PR: {ap:.4f}   NB:        €{nb:,.0f}")
    print(f"  TP={int(tp):,}  FP={int(fp):,}  FN={int(fn):,}")
    print(f"{'─'*55}")
    return dict(recall=rec, precision=prec, f2=f2, auc_pr=ap, auc_roc=auc,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), nb=nb,
                threshold=threshold)


# ── Load data ─────────────────────────────────────────────────────────────────
print("\n[1/8] Loading data ...")
t0 = time.time()

CHUNK = 200_000
chunks = []
for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK):
    for col in BINARY_COLS:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype("int8")
    for col in chunk.select_dtypes("float64").columns:
        chunk[col] = chunk[col].astype("float32")
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
df.sort_values(DATE_COL, inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"   {len(df):,} rows × {df.shape[1]} cols  |  {time.time()-t0:.1f}s")


# ── Split ─────────────────────────────────────────────────────────────────────
print("\n[2/8] Chronological split (80 / 10 / 10) ...")
n        = len(df)
n_train  = int(n * TRAIN_SIZE)
n_val    = int(n * (TRAIN_SIZE + VAL_SIZE))
train_df = df.iloc[:n_train]
val_df   = df.iloc[n_train:n_val]
test_df  = df.iloc[n_val:]

y_train  = train_df[TARGET].values.astype("int8")
y_val    = val_df[TARGET].values.astype("int8")
y_test   = test_df[TARGET].values.astype("int8")

X_train  = train_df.drop(columns=[TARGET, DATE_COL] + DROP_COLS, errors="ignore")
X_val    = val_df.drop(columns=[TARGET, DATE_COL]  + DROP_COLS, errors="ignore")
X_test   = test_df.drop(columns=[TARGET, DATE_COL] + DROP_COLS, errors="ignore")

for split, y, df_ in [("Train", y_train, train_df), ("Val", y_val, val_df), ("Test", y_test, test_df)]:
    print(f"   {split}: {len(y):>8,} rows  fraud={y.sum():,} ({y.mean()*100:.3f}%)"
          f"  |  {df_[DATE_COL].min().date()} → {df_[DATE_COL].max().date()}")


# ── Fill missing categoricals with 'Unknown' ──────────────────────────────────
for col in CAT_COLS:
    for X in (X_train, X_val, X_test):
        if col in X.columns:
            X[col] = X[col].fillna("Unknown").astype(str)


# ── Monotone constraints ──────────────────────────────────────────────────────
feature_cols = X_train.columns.tolist()
mono_list    = [MONOTONE_MAP.get(c, 0) for c in feature_cols]
n_constrained = sum(1 for v in mono_list if v != 0)
print(f"\n   Monotone constraints: {n_constrained}/{len(feature_cols)} features")

# CatBoost wants cat_features as list of column indices
cat_indices = [i for i, c in enumerate(feature_cols) if c in CAT_COLS]
print(f"   Categorical features (native): {len(cat_indices)}")


# ── Train CatBoost (main model) ───────────────────────────────────────────────
fraud_ratio = float((y_train == 0).sum() / y_train.sum())
print(f"\n[3/8] Training CatBoost (class_weight 1:{fraud_ratio:.0f}, ordered boosting) ...")

SPIKE_MONTHS       = {"2025-10", "2025-11"}
train_months       = train_df[DATE_COL].dt.to_period("M").astype(str)
spike_mask         = train_months.isin(SPIKE_MONTHS).values
n_spike_fraud      = int(y_train[spike_mask].sum())
n_nonspike_fraud   = int(y_train[~spike_mask].sum())

cb_params = dict(
    loss_function         = "Logloss",
    eval_metric           = "AUC",
    iterations            = 3000,         # more room to converge with lower lr
    learning_rate         = 0.01,         # finer optimisation → better generalisation
    depth                 = 6,
    l2_leaf_reg           = 5.0,          # stronger regularisation → less spike overfitting
    subsample             = 0.80,         # row-level bagging (like LightGBM bagging_fraction)
    class_weights         = [1.0, fraud_ratio],
    cat_features          = cat_indices,
    monotone_constraints  = mono_list,
    early_stopping_rounds = 300,          # more patience for slower lr
    verbose               = 100,
    random_seed           = RANDOM_SEED,
    task_type             = "CPU",
    thread_count          = 2,
)

train_pool = Pool(X_train, label=y_train, cat_features=cat_indices,
                  feature_names=feature_cols)
val_pool   = Pool(X_val,   label=y_val,   cat_features=cat_indices,
                  feature_names=feature_cols)

t1 = time.time()
model_main = CatBoostClassifier(**cb_params)
model_main.fit(train_pool, eval_set=val_pool, use_best_model=True)
print(f"   Main model: {model_main.tree_count_} trees  |  {time.time()-t1:.1f}s")


# ── Ensemble: non-spike sub-model ─────────────────────────────────────────────
print("\n[4/8] Ensemble: non-spike sub-model ...")
cb_nonspike = CatBoostClassifier(**{
    **cb_params,
    "class_weights": [1.0, float((y_train[~spike_mask] == 0).sum() / max(n_nonspike_fraud, 1))],
    "verbose": 0,
})
nonspike_pool = Pool(X_train[~spike_mask], label=y_train[~spike_mask],
                     cat_features=cat_indices, feature_names=feature_cols)
nonspike_val  = Pool(X_val, label=y_val, cat_features=cat_indices,
                     feature_names=feature_cols)
cb_nonspike.fit(nonspike_pool, eval_set=nonspike_val, use_best_model=True)
print(f"   Non-spike model: {cb_nonspike.tree_count_} trees")

# Tune blend on val
vp_main  = model_main.predict_proba(val_pool)[:, 1]
vp_nons  = cb_nonspike.predict_proba(val_pool)[:, 1]
best_auc, best_alpha = 0.0, (1.0, 0.0)
for a in np.arange(0.3, 1.0, 0.1):
    b = round(1 - a, 8)
    blend_auc = roc_auc_score(y_val, a * vp_main + b * vp_nons)
    if blend_auc > best_auc:
        best_auc, best_alpha = blend_auc, (round(a, 2), round(b, 2))
print(f"   Best blend: main={best_alpha[0]} non-spike={best_alpha[1]}"
      f"  val AUC-ROC={best_auc:.4f}  (vs single {roc_auc_score(y_val, vp_main):.4f})")

val_probs = best_alpha[0] * vp_main + best_alpha[1] * vp_nons


# ── Isotonic calibration + prior adjustment ───────────────────────────────────
print("\n[5/8] Isotonic calibration + prior adjustment ...")
iso_cal      = IsotonicRegression(out_of_bounds="clip")
iso_cal.fit(val_probs, y_val)
val_probs_cal = iso_cal.predict(val_probs)
print(f"   Val fraud rate:        {y_val.mean()*100:.4f}%")
print(f"   Mean calibrated score: {val_probs_cal.mean()*100:.4f}%")

train_prior  = float(y_train.mean())
deploy_prior = float(y_val.mean())
log_shift    = (np.log(deploy_prior / (1 - deploy_prior))
                - np.log(train_prior  / (1 - train_prior)))
print(f"   Prior shift: {log_shift:.4f}")

def _prior_adjust(probs, shift):
    return expit(sp_logit(np.clip(probs, 1e-7, 1 - 1e-7)) + shift)

val_probs_adj = _prior_adjust(val_probs_cal, log_shift)


# ── Profit-optimal threshold ──────────────────────────────────────────────────
print("\n[6/8] Profit-optimal threshold ...")
max_adj        = float(val_probs_adj.max())
thresholds_adj = np.linspace(0.001, max_adj * 0.99, 500)
nb_arr, rec_adj, prec_adj = [], [], []
for t in thresholds_adj:
    yp = (val_probs_adj >= t).astype(int)
    tp = int((yp & y_val.astype(bool)).sum())
    fp = int(yp.sum()) - tp
    nb_arr.append(net_benefit(tp, fp))
    rec_adj.append(recall_score(y_val, yp, zero_division=0))
    prec_adj.append(precision_score(y_val, yp, zero_division=0))

idx_opt  = int(np.argmax(nb_arr))
THRESHOLD = float(thresholds_adj[idx_opt])
print(f"   Threshold={THRESHOLD:.4f}  "
      f"Val Recall={rec_adj[idx_opt]:.4f}  Precision={prec_adj[idx_opt]:.4f}  "
      f"NB=€{nb_arr[idx_opt]:,.0f}")

val_results = evaluate(y_val, val_probs_adj, THRESHOLD, "VALIDATION SET")


# ── Test evaluation ───────────────────────────────────────────────────────────
print("\n[7/8] Final evaluation on TEST SET ...")
test_pool      = Pool(X_test, label=y_test, cat_features=cat_indices,
                      feature_names=feature_cols)
test_raw       = (best_alpha[0] * model_main.predict_proba(test_pool)[:, 1]
                + best_alpha[1] * cb_nonspike.predict_proba(test_pool)[:, 1])
test_probs     = _prior_adjust(iso_cal.predict(test_raw), log_shift)
test_results   = evaluate(y_test, test_probs, THRESHOLD, "TEST SET")


# ── Save artifacts ────────────────────────────────────────────────────────────
print("\n[8/8] Saving artifacts ...")
joblib.dump({
    "model_main": model_main, "model_nonspike": cb_nonspike,
    "alpha": best_alpha, "threshold": THRESHOLD,
    "feature_cols": feature_cols, "cat_indices": cat_indices,
}, OUT_MODELS / "catboost_model.pkl")
joblib.dump({"iso_cal": iso_cal, "log_shift": log_shift},
            OUT_MODELS / "catboost_calibration.pkl")

# Feature importance chart
fi = pd.DataFrame({
    "feature": feature_cols,
    "importance": model_main.get_feature_importance(),
}).sort_values("importance", ascending=False).head(20)
fi["pct"] = fi["importance"] / fi["importance"].sum() * 100

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
colors_bar = ["#1E3A5F" if i < 5 else "#6D9DC5" for i in range(len(fi))]
ax.barh(fi["feature"][::-1], fi["pct"][::-1], color=colors_bar[::-1],
        edgecolor="white", linewidth=0.5)
for i, (_, row) in enumerate(fi[::-1].iterrows()):
    ax.text(row["pct"] + 0.1, i, f"{row['pct']:.1f}%", va="center", fontsize=8)
ax.set_xlabel("Feature Importance (% of total)", fontsize=10)
ax.set_title("Top 20 Feature Importances — CatBoost\n(Ordered boosting, native categorical encoding)",
             fontsize=13, fontweight="bold", color="#1E3A5F")
ax.grid(True, alpha=0.2, axis="x")
plt.tight_layout()
plt.savefig(OUT_CHARTS / "catboost_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\n{'='*60}")
print(f"  CATBOOST RESULTS")
print(f"  Trees (main):     {model_main.tree_count_}")
print(f"  Trees (nonspike): {cb_nonspike.tree_count_}")
print(f"  Blend:            main={best_alpha[0]} non-spike={best_alpha[1]}")
print(f"  Test AUC-ROC:     {test_results['auc_roc']:.4f}")
print(f"  Test Recall:      {test_results['recall']*100:.1f}%")
print(f"  Test Precision:   {test_results['precision']*100:.1f}%")
print(f"  Test Net benefit: €{test_results['nb']:,.0f}")
print(f"{'='*60}")
print("\nOutputs: outputs/models/catboost_model.pkl")
print("         outputs/charts/catboost/catboost_feature_importance.png")
