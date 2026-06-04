"""
hybrid_lgbm.py
==============
Train the final LightGBM model on [tabular snapshot + LSTM embeddings].

The LSTM behavioral embeddings capture sequential card patterns (velocity
acceleration, geographic jumps, channel switches) that hand-crafted
count-based features cannot represent. LightGBM then combines those
embeddings with static transaction and merchant features for the final
fraud/legit decision.

Run:  python hybrid_lgbm.py

Leakage guarantees:
  - Categorical encoders fit on train only.
  - Threshold selected on val only.
  - Test evaluated exactly once at the end.

Inputs:
  outputs/hybrid/splits/tabular_{train,val,test}.parquet
  outputs/hybrid/features/emb_{train,val,test}.parquet

Outputs:
  outputs/hybrid/models/hybrid_lgbm.pkl
  outputs/hybrid/models/hybrid_encoders.pkl
  outputs/hybrid/results/hybrid_metrics.json
  outputs/hybrid/results/hybrid_threshold_curve.csv
  outputs/hybrid/results/hybrid_results_table.csv   ← head-to-head vs baseline
  outputs/hybrid/charts/*.png
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import lightgbm as lgb
import category_encoders as ce
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve,
    average_precision_score, roc_auc_score,
    f1_score, recall_score, precision_score,
)
from pathlib import Path

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
SPLITS_DIR  = SCRIPT_DIR / "outputs" / "hybrid" / "splits"
EMB_DIR     = SCRIPT_DIR / "outputs" / "hybrid" / "features"
OUT_MODELS  = SCRIPT_DIR / "outputs" / "hybrid" / "models"
OUT_RESULTS = SCRIPT_DIR / "outputs" / "hybrid" / "results"
OUT_CHARTS  = SCRIPT_DIR / "outputs" / "hybrid" / "charts"
BASELINE_RESULTS = SCRIPT_DIR / "outputs" / "results" / "results_table.csv"

for d in (OUT_MODELS, OUT_RESULTS, OUT_CHARTS):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# ─── Encoding config ──────────────────────────────────────────────────────────
# High-cardinality categoricals: leave-one-out target encoding (no leakage)
CAT_TARGET_ENCODE = ["SECTOR", "PAIS_EMISOR", "LOCALIDAD"]

# Low-cardinality categoricals: one-hot
# MARCA_TARJETA added here (was missing from baseline fraud_model_pipeline.py)
CAT_ONEHOT = ["SEGMENTO", "MARCA_TARJETA"]

TOP_N_DIVISA = 10   # top-N currencies kept; rest bucketed as DIVISA_other

# Columns to drop before training (audit IDs — not model inputs)
DROP_COLS = ["row_id", "entity_id", "FECHA_DT", "OPE_ID", "FUC_NORM", "PAN"]

TARGET = "IND_FRAUDE"

# Binary flags: already 0/1 int8 — cast explicitly for memory efficiency
BINARY_COLS = [
    "is_negative_amount", "has_fx_discrepancy", "is_mit", "is_moto",
    "is_weekend", "is_night", "is_foreign_issuer", "is_non_eea_issuer",
    "is_non_euro", "is_debit", "IS_MERCHANT_UNKNOWN", "merchant_has_denials",
    "is_round_amount", "pan_has_denial",
]


# ─── Helpers ──────────────────────────────────────────────────────────────────
def fb_score(y_true, y_prob, threshold, beta=2.0):
    y_pred = (y_prob >= threshold).astype(int)
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    if p + r == 0:
        return 0.0
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r)


def evaluate(y_true, y_prob, threshold, label=""):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    rec  = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    f2   = fb_score(y_true, y_prob, threshold)
    ap   = average_precision_score(y_true, y_prob)
    auc  = roc_auc_score(y_true, y_prob)
    print(f"\n{'─'*55}")
    print(f"  {label}  |  threshold={threshold:.4f}")
    print(f"{'─'*55}")
    print(f"  Recall:     {rec:.4f}   Precision: {prec:.4f}")
    print(f"  F1:         {f1:.4f}   F2:        {f2:.4f}")
    print(f"  AUC-PR:     {ap:.4f}   AUC-ROC:   {auc:.4f}")
    print(f"  TP={tp:,}  FP={fp:,}  FN={fn:,}  TN={tn:,}")
    print(f"{'─'*55}")
    return dict(recall=rec, precision=prec, f1=f1, f2=f2,
                auc_pr=ap, auc_roc=auc, tp=tp, fp=fp, fn=fn, tn=tn,
                threshold=threshold)


# ─── Step 1: Load and join tabular + embeddings ───────────────────────────────
print("\n[1/8] Loading tabular splits and LSTM embeddings ...")

def load_split(split_name):
    """
    Load tabular parquet and embedding parquet, inner-join on row_id.
    Returns (X, y) where X has tabular features + LSTM embedding columns.
    """
    tab = pd.read_parquet(SPLITS_DIR / f"tabular_{split_name}.parquet")
    emb = pd.read_parquet(EMB_DIR    / f"emb_{split_name}.parquet")

    # Inner join — 1:1 contract verified by embedding_infer.py
    merged = tab.merge(emb, on="row_id", how="inner")
    assert len(merged) == len(tab) == len(emb), (
        f"Row count mismatch after join in {split_name}: "
        f"tab={len(tab)} emb={len(emb)} merged={len(merged)}"
    )

    y = merged[TARGET].astype(np.int8)
    X = merged.drop(columns=[TARGET])
    return X, y


X_train, y_train = load_split("train")
X_val,   y_val   = load_split("val")
X_test,  y_test  = load_split("test")

for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    print(f"  {name}: {len(y):>10,} rows  |  fraud={y.sum():,}  ({y.mean()*100:.3f}%)")

# Confirm embedding columns are present
emb_cols = [c for c in X_train.columns if c.startswith("emb_")]
print(f"  LSTM embedding dimensions: {len(emb_cols)}")


# ─── Step 2: Categorical encoding ────────────────────────────────────────────
print("\n[2/8] Encoding categoricals ...")

# DIVISA frequency grouping — fit on train
top_divisa = X_train["DIVISA"].value_counts().nlargest(TOP_N_DIVISA).index.tolist()
for X in (X_train, X_val, X_test):
    X["DIVISA"] = X["DIVISA"].where(X["DIVISA"].isin(top_divisa), other="DIVISA_other")

cat_onehot_all = CAT_ONEHOT + ["DIVISA"]

# LOO target encoding for high-cardinality columns — fit on train + y_train
loo = ce.LeaveOneOutEncoder(cols=CAT_TARGET_ENCODE, sigma=0.05, random_state=RANDOM_SEED)
X_train[CAT_TARGET_ENCODE] = loo.fit_transform(
    X_train[CAT_TARGET_ENCODE], y_train).astype("float32")
X_val[CAT_TARGET_ENCODE]   = loo.transform(X_val[CAT_TARGET_ENCODE]).astype("float32")
X_test[CAT_TARGET_ENCODE]  = loo.transform(X_test[CAT_TARGET_ENCODE]).astype("float32")
print(f"  LOO-encoded: {CAT_TARGET_ENCODE}")

# One-hot encoding for low-cardinality columns — fit on train
# handle_unknown='ignore' silently zeros out unseen categories at inference
ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
ohe.fit(X_train[cat_onehot_all])
ohe_cols = ohe.get_feature_names_out(cat_onehot_all)

for X in (X_train, X_val, X_test):
    arr = ohe.transform(X[cat_onehot_all]).astype("int8")
    ohe_df = pd.DataFrame(arr, columns=ohe_cols, index=X.index)
    X.drop(columns=cat_onehot_all, inplace=True)
    for col in ohe_cols:
        X[col] = ohe_df[col].values

print(f"  OHE produced {len(ohe_cols)} binary columns for {cat_onehot_all}")

# Cast binary flags
for X in (X_train, X_val, X_test):
    for col in BINARY_COLS:
        if col in X.columns:
            X[col] = X[col].astype("int8")

# Drop audit columns
drop_present = [c for c in DROP_COLS if c in X_train.columns]
X_train.drop(columns=drop_present, inplace=True)
X_val.drop(columns=drop_present,   inplace=True)
X_test.drop(columns=drop_present,  inplace=True)

# Sanitise column names for LightGBM
import re
def _sanitize(name):
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name))

X_train.columns = [_sanitize(c) for c in X_train.columns]
X_val.columns   = [_sanitize(c) for c in X_val.columns]
X_test.columns  = [_sanitize(c) for c in X_test.columns]

feature_cols = X_train.columns.tolist()
n_emb_feats  = len([c for c in feature_cols if c.startswith("emb_")])
print(f"\n  Total features after encoding: {len(feature_cols)}")
print(f"    of which LSTM embeddings:    {n_emb_feats}")
print(f"    of which tabular:            {len(feature_cols) - n_emb_feats}")


# ─── Step 3: Class weight ──────────────────────────────────────────────────────
fraud_ratio = (y_train == 0).sum() / y_train.sum()
print(f"\n[3/8] Class imbalance: {y_train.sum():,} fraud / {(y_train==0).sum():,} legit  "
      f"(ratio={fraud_ratio:.0f}:1)")


# ─── Step 4: Train LightGBM ───────────────────────────────────────────────────
print(f"\n[4/8] Training LightGBM (scale_pos_weight={fraud_ratio:.0f}) ...")

lgb_params = {
    "objective":         "binary",
    "metric":            "average_precision",
    "boosting_type":     "gbdt",
    "num_leaves":        91,
    "min_child_samples": 150,
    "learning_rate":     0.05,
    "feature_fraction":  0.75,
    "bagging_fraction":  0.80,
    "bagging_freq":      5,
    "reg_alpha":         0.10,
    "reg_lambda":        1.0,
    "scale_pos_weight":  fraud_ratio,
    "max_bin":           127,
    "n_jobs":            2,
    "random_state":      RANDOM_SEED,
    "verbose":           -1,
}

lgb_train = lgb.Dataset(
    X_train.values, label=y_train.values,
    feature_name=feature_cols, free_raw_data=False,
)
lgb_val = lgb.Dataset(
    X_val.values, label=y_val.values,
    feature_name=feature_cols, reference=lgb_train, free_raw_data=False,
)

callbacks = [
    lgb.early_stopping(stopping_rounds=60, verbose=False),
    lgb.log_evaluation(period=50),
]

lgb_model = lgb.train(
    lgb_params, lgb_train,
    num_boost_round=1500,
    valid_sets=[lgb_val],
    callbacks=callbacks,
)
print(f"  Trees: {lgb_model.num_trees()}")


# ─── Step 5: Threshold tuning on val ─────────────────────────────────────────
print("\n[5/8] Threshold tuning on validation set ...")

val_probs  = lgb_model.predict(X_val.values)
thresholds = np.arange(0.01, 0.51, 0.005)

f2_arr, rec_arr, prec_arr = [], [], []
for t in thresholds:
    y_pred = (val_probs >= t).astype(int)
    f2_arr.append(fb_score(y_val.values, val_probs, t))
    rec_arr.append(recall_score(y_val.values, y_pred, zero_division=0))
    prec_arr.append(precision_score(y_val.values, y_pred, zero_division=0))

f2_arr   = np.array(f2_arr)
rec_arr  = np.array(rec_arr)
prec_arr = np.array(prec_arr)
f1_arr   = np.where(
    (prec_arr + rec_arr) > 0,
    2 * prec_arr * rec_arr / (prec_arr + rec_arr), 0.0,
)

# Option A: max F1 subject to recall ≥ 0.70
mask_a = rec_arr >= 0.70
idx_a  = np.where(mask_a)[0][f1_arr[mask_a].argmax()] if mask_a.any() else f1_arr.argmax()
thr_a  = float(thresholds[idx_a])

# Option B: max F2 subject to recall ≥ 0.70 AND precision ≥ 0.25
mask_b = (rec_arr >= 0.70) & (prec_arr >= 0.25)
idx_b  = np.where(mask_b)[0][f2_arr[mask_b].argmax()] if mask_b.any() else f2_arr.argmax()
thr_b  = float(thresholds[idx_b])

def _quick(thr):
    y_pred = (val_probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val.values, y_pred).ravel()
    nb = tp * 180.0 - (tp + fp) * 15.0   # €180/fraud caught, €15/alert
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                rec=recall_score(y_val.values, y_pred, zero_division=0),
                prec=precision_score(y_val.values, y_pred, zero_division=0),
                f1=f1_score(y_val.values, y_pred, zero_division=0),
                f2=fb_score(y_val.values, val_probs, thr),
                nb=nb)

r_a, r_b = _quick(thr_a), _quick(thr_b)

print(f"\n  {'':30}  {'Option A (F1)':>16}  {'Option B (F2+prec≥0.25)':>22}")
for key, label in [("thr",  "Threshold"), ("rec",  "Recall"),
                   ("prec", "Precision"), ("f1",   "F1"),
                   ("f2",   "F2"),        ("nb",   "Net benefit (€, val)")]:
    va = thr_a if key == "thr" else r_a[key]
    vb = thr_b if key == "thr" else r_b[key]
    fmt = "{:>16.4f}  {:>22.4f}" if key != "nb" else "{:>16,.0f}  {:>22,.0f}"
    print(f"  {label:30}  " + fmt.format(va, vb))

THRESHOLD = thr_a if r_a["nb"] >= r_b["nb"] else thr_b
chosen    = "A" if r_a["nb"] >= r_b["nb"] else "B"
print(f"\n  Selected: Option {chosen}  threshold={THRESHOLD:.4f}")

# Save threshold curve
pd.DataFrame({
    "threshold": thresholds,
    "recall": rec_arr, "precision": prec_arr,
    "f1": f1_arr, "f2": f2_arr,
}).to_csv(OUT_RESULTS / "hybrid_threshold_curve.csv", index=False)

val_results  = evaluate(y_val.values,  val_probs, THRESHOLD, "HYBRID — VALIDATION")


# ─── Step 6: Test evaluation (one shot) ──────────────────────────────────────
print("\n[6/8] Final evaluation on TEST SET ...")
test_probs   = lgb_model.predict(X_test.values)
test_results = evaluate(y_test.values, test_probs, THRESHOLD, "HYBRID — TEST")


# ─── Step 7: Save artifacts ───────────────────────────────────────────────────
print("\n[7/8] Saving model artifacts ...")

joblib.dump({"model": lgb_model, "threshold": THRESHOLD},
            OUT_MODELS / "hybrid_lgbm.pkl")
joblib.dump({"loo": loo, "ohe": ohe, "feature_cols": feature_cols,
             "top_divisa": top_divisa},
            OUT_MODELS / "hybrid_encoders.pkl")

metrics = {
    "threshold": THRESHOLD,
    "val":  {k: round(float(v), 6) for k, v in val_results.items()},
    "test": {k: round(float(v), 6) for k, v in test_results.items()},
}
with open(OUT_RESULTS / "hybrid_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Head-to-head comparison table vs baseline fraud_model_pipeline.py
rows = [{
    "model":         "Hybrid (LSTM + LightGBM)",
    "threshold":     round(THRESHOLD, 4),
    "val_recall":    round(val_results["recall"], 4),
    "val_precision": round(val_results["precision"], 4),
    "val_f2":        round(val_results["f2"], 4),
    "val_auc_pr":    round(val_results["auc_pr"], 4),
    "test_recall":   round(test_results["recall"], 4),
    "test_precision":round(test_results["precision"], 4),
    "test_f2":       round(test_results["f2"], 4),
    "test_auc_pr":   round(test_results["auc_pr"], 4),
    "test_tp":       test_results["tp"],
    "test_fp":       test_results["fp"],
    "test_fn":       test_results["fn"],
    "test_tn":       test_results["tn"],
}]

if BASELINE_RESULTS.exists():
    baseline = pd.read_csv(BASELINE_RESULTS)
    baseline.columns = [c.lower().replace(" ", "_") for c in baseline.columns]
    baseline.rename(columns={"model": "model"}, inplace=True)
    rows.append(baseline.iloc[0].to_dict())
    print("  Baseline results loaded from fraud_model_pipeline.py output.")
else:
    print("  Baseline results not found — run fraud_model_pipeline.py first for comparison.")

comparison = pd.DataFrame(rows)
comparison.to_csv(OUT_RESULTS / "hybrid_results_table.csv", index=False)
print("\n" + comparison[["model","test_recall","test_precision","test_f2","test_auc_pr"]].to_string(index=False))


# ─── Step 8: Charts ───────────────────────────────────────────────────────────
print("\n[8/8] Generating charts ...")

# ── Chart 1: Confusion matrix ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
cm_vals = np.array([[test_results["tn"], test_results["fp"]],
                    [test_results["fn"], test_results["tp"]]])
labels  = [["Correctly\nCleared\n(TN)", "False Alarms\n(FP)"],
           ["Missed\nFraud\n(FN)", "Fraud\nCaught\n(TP)"]]
colors  = [["#D4EFDF", "#FDEBD0"], ["#FADBD8", "#A9DFBF"]]
for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j, 1-i), 1, 1,
                     facecolor=colors[i][j], edgecolor="white", linewidth=3))
        ax.text(j+0.5, 1-i+0.55, f"{cm_vals[i,j]:,}", ha="center",
                va="center", fontsize=18, fontweight="bold", color="#2C3E50")
        ax.text(j+0.5, 1-i+0.28, labels[i][j], ha="center",
                va="center", fontsize=9, color="#555555")
        pct = cm_vals[i,j] / cm_vals.sum() * 100
        ax.text(j+0.5, 1-i+0.10, f"({pct:.2f}%)", ha="center",
                va="center", fontsize=8, color="#888888")
ax.set_xlim(0,2); ax.set_ylim(0,2)
ax.set_xticks([0.5, 1.5]); ax.set_yticks([0.5, 1.5])
ax.set_xticklabels(["Predicted: Legitimate", "Predicted: Fraud"], fontsize=11)
ax.set_yticklabels(["Actual: Fraud", "Actual: Legitimate"], fontsize=11)
ax.set_title(f"Confusion Matrix — Hybrid LSTM+LightGBM\nThreshold = {THRESHOLD:.4f}",
             fontsize=13, fontweight="bold", color="#1E3A5F")
ax.tick_params(length=0)
ax.text(1.0, -0.12,
        f"Recall={test_results['recall']:.3f}  |  Precision={test_results['precision']:.3f}  |  "
        f"F2={test_results['f2']:.3f}  |  AUC-PR={test_results['auc_pr']:.3f}",
        transform=ax.transAxes, ha="center", fontsize=10, color="#1E3A5F", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_CHARTS / "hybrid_confusion_matrix.png", dpi=150,
            bbox_inches="tight", facecolor="#F8F9FA")
plt.close()
print("  ✓ hybrid_confusion_matrix.png")

# ── Chart 2: PR curve ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
prec_c, rec_c, _ = precision_recall_curve(y_test.values, test_probs)
ax.plot(rec_c, prec_c, color="#1E3A5F", lw=2.5,
        label=f"Hybrid LSTM+LightGBM  AUC-PR={test_results['auc_pr']:.4f}")
ax.axhline(y_test.mean(), color="#999999", lw=1.5, linestyle=":",
           label=f"No-skill baseline ({y_test.mean():.4f})")
ax.scatter([test_results["recall"]], [test_results["precision"]],
           color="#C0392B", s=140, zorder=5, marker="*")
ax.annotate(
    f"Operating point\nRecall={test_results['recall']:.3f}\nPrec={test_results['precision']:.3f}",
    xy=(test_results["recall"], test_results["precision"]),
    xytext=(test_results["recall"] - 0.25, test_results["precision"] + 0.10),
    fontsize=9, color="#C0392B",
    arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
)
ax.set_xlabel("Recall", fontsize=12); ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curve — Hybrid Model (Test Set)",
             fontsize=14, fontweight="bold", color="#1E3A5F")
ax.legend(fontsize=10, framealpha=0.85)
ax.grid(True, alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout()
plt.savefig(OUT_CHARTS / "hybrid_pr_curve.png", dpi=150,
            bbox_inches="tight", facecolor="#F8F9FA")
plt.close()
print("  ✓ hybrid_pr_curve.png")

# ── Chart 3: Feature importance (top 30, LSTM embeddings highlighted) ─────────
importance = lgb_model.feature_importance(importance_type="gain")
all_imp_total = importance.sum()
imp_df = (
    pd.DataFrame({"feature": feature_cols, "importance": importance})
    .assign(pct=lambda x: x["importance"] / all_imp_total * 100)
    .sort_values("pct", ascending=False)
    .head(30)
)
X_CAP = 10.0
imp_df["plot_val"] = imp_df["pct"].clip(upper=X_CAP)

fig, ax = plt.subplots(figsize=(10, 9))
fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
bar_colors = [
    "#E87722" if f.startswith("emb_") else "#1E3A5F" if i < 5 else "#6D9DC5"
    for i, f in enumerate(imp_df["feature"][::-1])
]
bars = ax.barh(imp_df["feature"][::-1], imp_df["plot_val"][::-1],
               color=bar_colors, edgecolor="white", linewidth=0.5)
for bar, (_, row) in zip(bars, imp_df[::-1].iterrows()):
    pct  = row["pct"]
    xpos = min(bar.get_width(), X_CAP)
    label = f"{pct:.1f}%" + (" ▶" if pct > X_CAP else "")
    ax.text(xpos + 0.12, bar.get_y() + bar.get_height() / 2,
            label, va="center", ha="left", fontsize=8,
            color="#C0392B" if pct > X_CAP else "#444444",
            fontweight="bold" if pct > X_CAP else "normal")
ax.set_xlabel("Feature Importance (% of total gain) — capped at 10%", fontsize=10)
ax.set_title("Top 30 Feature Importances — Hybrid LSTM+LightGBM\n"
             "(orange = LSTM behavioral embeddings)",
             fontsize=13, fontweight="bold", color="#1E3A5F")
ax.grid(True, alpha=0.2, axis="x")
ax.set_xlim(0, X_CAP * 1.25)
p1 = mpatches.Patch(color="#E87722", label="LSTM behavioral embeddings")
p2 = mpatches.Patch(color="#1E3A5F", label="Top 5 tabular features")
p3 = mpatches.Patch(color="#6D9DC5", label="Other tabular features")
ax.legend(handles=[p1, p2, p3], fontsize=9)
plt.tight_layout()
plt.savefig(OUT_CHARTS / "hybrid_feature_importance.png", dpi=150,
            bbox_inches="tight", facecolor="#F8F9FA")
plt.close()
print("  ✓ hybrid_feature_importance.png")

# ── Chart 4: Threshold sensitivity ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
ax.plot(thresholds, rec_arr,  color="#1E3A5F", lw=2.5, label="Recall")
ax.plot(thresholds, prec_arr, color="#E87722", lw=2.5, label="Precision")
ax.plot(thresholds, f2_arr,   color="#27AE60", lw=2.5, label="F2 Score")
ax.plot(thresholds, f1_arr,   color="#8E44AD", lw=2.0, linestyle="--", label="F1 Score")
ax.axvline(THRESHOLD, color="#C0392B", lw=2, linestyle="--",
           label=f"Selected threshold ({THRESHOLD:.4f})")
ax.axhline(0.70, color="#AAAAAA", lw=1, linestyle=":", alpha=0.7,
           label="Recall floor (0.70)")
ax.set_xlabel("Decision Threshold", fontsize=12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title(f"Threshold Sensitivity — Hybrid Model (Validation Set)\n"
             f"Option {chosen} selected",
             fontsize=13, fontweight="bold", color="#1E3A5F")
ax.legend(fontsize=10, framealpha=0.85)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, max(0.55, THRESHOLD + 0.05)); ax.set_ylim(0, 1.0)
plt.tight_layout()
plt.savefig(OUT_CHARTS / "hybrid_threshold_sensitivity.png", dpi=150,
            bbox_inches="tight", facecolor="#F8F9FA")
plt.close()
print("  ✓ hybrid_threshold_sensitivity.png")

print(f"\n{'='*60}")
print(f"  HYBRID MODEL COMPLETE")
print(f"  Test  Recall:    {test_results['recall']:.4f}")
print(f"  Test  Precision: {test_results['precision']:.4f}")
print(f"  Test  F2:        {test_results['f2']:.4f}")
print(f"  Test  AUC-PR:    {test_results['auc_pr']:.4f}")
print(f"{'='*60}")
print("\nOutputs saved to outputs/hybrid/")
print("Head-to-head: outputs/hybrid/results/hybrid_results_table.csv")
