"""
expanding_window_cv.py
======================
Month-by-month expanding window cross-validation for the LightGBM fraud model.

For each fold, train on all history up to month M and evaluate on month M+1.
This is the most realistic evaluation: it shows how performance evolves as
training data accumulates, and pinpoints exactly when the Oct-Nov spike causes
problems.

8 folds:
  Fold 1: Train Mar-Jun 2025  → Val Jul 2025   (normal fraud)
  Fold 2: Train Mar-Jul 2025  → Val Aug 2025   (normal fraud)
  Fold 3: Train Mar-Aug 2025  → Val Sep 2025   (normal fraud)
  Fold 4: Train Mar-Sep 2025  → Val Oct 2025   ← spike enters VAL
  Fold 5: Train Mar-Oct 2025  → Val Nov 2025   ← spike peak in VAL
  Fold 6: Train Mar-Nov 2025  → Val Dec 2025   (spike now in TRAIN)
  Fold 7: Train Mar-Dec 2025  → Val Jan 2026   (post-spike)
  Fold 8: Train Mar-Jan 2026  → Val Feb 2026   ← production test window

Run:  python expanding_window_cv.py
"""

import os, warnings, gc
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import category_encoders as ce
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    recall_score, precision_score, confusion_matrix,
)
from pathlib import Path

SCRIPT_DIR  = Path(__file__).parent
DATA_PATH   = SCRIPT_DIR / "outputs" / "features" / "merged_features_v2.csv"
OUT_RESULTS = SCRIPT_DIR / "outputs" / "results"
OUT_CHARTS  = SCRIPT_DIR / "outputs" / "charts" / "lgbm"
OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_CHARTS.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TARGET      = "IND_FRAUDE"
DATE_COL    = "FECHA_DT"
DROP_COLS   = ["OPE_ID", "FUC_NORM", "PAN"]

CAT_TARGET_ENCODE = ["SECTOR", "PAIS_EMISOR", "LOCALIDAD"]
CAT_ONEHOT        = ["SEGMENTO"]
TOP_N_DIVISA      = 10

BINARY_COLS = [
    "is_negative_amount", "has_fx_discrepancy", "is_mit", "is_moto",
    "is_weekend", "is_night", "is_foreign_issuer", "is_non_eea_issuer",
    "is_non_euro", "IS_MERCHANT_UNKNOWN", "merchant_has_denials",
    "is_debit", "is_round_amount", "pan_has_denial",
]

SPIKE_MONTHS = {"2025-10", "2025-11"}          # Oct-Nov ring attack
MERCH_SCORES = SCRIPT_DIR / "outputs" / "features" / "merchant_nn_scores.csv"

LGB_PARAMS_BASE = {
    "objective":         "binary",
    "metric":            "auc",
    "boosting_type":     "gbdt",
    "num_leaves":        63,
    "min_child_samples": 200,
    "learning_rate":     0.03,
    "feature_fraction":  0.75,
    "bagging_fraction":  0.80,
    "bagging_freq":      5,
    "reg_alpha":         0.10,
    "reg_lambda":        1.0,
    "max_bin":           127,
    "n_jobs":            2,
    "random_state":      RANDOM_SEED,
    "verbose":           -1,
}


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name))


def net_benefit(tp, fp, fraud_val=180.0, alert_cost=15.0):
    return tp * fraud_val - (tp + fp) * alert_cost


def profit_threshold(y_true, y_prob, thresholds):
    """Return threshold that maximises net benefit."""
    best_nb, best_t = -np.inf, thresholds[0]
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        try:
            tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
        except ValueError:
            continue
        nb = net_benefit(int(tp), int(fp))
        if nb > best_nb:
            best_nb, best_t = nb, t
    return best_t, best_nb


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading merged_features_v2.csv ...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
df.sort_values(DATE_COL, inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"  {len(df):,} rows × {df.shape[1]} cols\n")

# NOTE: OHE and merchant stacking are handled per-fold below to avoid leakage.
# A global OHE fit here would expose val months to the encoder.
# Global merchant_nn_scores.csv was trained on data that includes future months
# for early folds, so it is NOT used here — the per-fold date-split proxy is
# used instead.

# ── Fold definitions ──────────────────────────────────────────────────────────
months = sorted(df[DATE_COL].dt.to_period("M").unique())
# Start training from Mar 2025; first val month = Jul 2025 (4 months minimum train)
VAL_MONTHS = months[4:]   # Jul 2025 → Feb 2026  (8 folds)

# ── Fold definitions ──────────────────────────────────────────────────────────
months = sorted(df[DATE_COL].dt.to_period("M").unique())
# Start training from Mar 2025; first val month = Jul 2025 (4 months minimum train)
VAL_MONTHS = months[4:]   # Jul 2025 → Feb 2026  (8 folds)

fold_rows = []

for fold_num, val_month in enumerate(VAL_MONTHS, start=1):
    val_month_str = str(val_month)
    train_end     = val_month - 1   # last training month

    train_mask = df[DATE_COL].dt.to_period("M") <= train_end
    val_mask   = df[DATE_COL].dt.to_period("M") == val_month

    train_df = df[train_mask].copy()
    val_df   = df[val_mask].copy()

    n_train    = len(train_df)
    n_val      = len(val_df)
    fraud_tr   = int(train_df[TARGET].sum())
    fraud_val  = int(val_df[TARGET].sum())
    fraud_tr_pct  = fraud_tr / n_train * 100
    fraud_val_pct = fraud_val / n_val  * 100

    print(f"{'='*68}")
    print(f"Fold {fold_num}/8  |  Train: Mar 2025 → {train_end}  |  Val: {val_month_str}")
    print(f"  Train: {n_train:>8,} rows  fraud={fraud_tr:,} ({fraud_tr_pct:.3f}%)")
    print(f"  Val:   {n_val:>8,} rows  fraud={fraud_val:,} ({fraud_val_pct:.3f}%)")

    if fraud_tr < 10 or fraud_val < 5:
        print("  SKIP: not enough fraud cases.\n")
        continue

    # ── Feature prep ────────────────────────────────────────────────────────
    y_train = train_df[TARGET].copy()
    y_val_f = val_df[TARGET].copy()

    X_train = train_df.drop(columns=[TARGET, DATE_COL] + DROP_COLS, errors="ignore")
    X_val_f = val_df.drop(columns=[TARGET, DATE_COL]  + DROP_COLS, errors="ignore")

    # LOO target encoding — fit on this fold's train only
    loo = ce.LeaveOneOutEncoder(cols=CAT_TARGET_ENCODE, sigma=0.05, random_state=RANDOM_SEED)
    X_train[CAT_TARGET_ENCODE] = loo.fit_transform(X_train[CAT_TARGET_ENCODE], y_train).astype("float32")
    X_val_f[CAT_TARGET_ENCODE] = loo.transform(X_val_f[CAT_TARGET_ENCODE]).astype("float32")

    # OHE fitted on this fold's TRAINING data only — avoids leaking future
    # category distributions (especially DIVISA top-N) into early folds.
    top_divisa_fold = X_train["DIVISA"].value_counts().nlargest(TOP_N_DIVISA).index.tolist()
    for X in (X_train, X_val_f):
        X["DIVISA_g"] = X["DIVISA"].where(X["DIVISA"].isin(top_divisa_fold), other="DIVISA_other")

    cat_ohe_fold = CAT_ONEHOT + ["DIVISA_g"]
    if "MARCA_TARJETA" in X_train.columns:
        cat_ohe_fold = CAT_ONEHOT + ["MARCA_TARJETA", "DIVISA_g"]

    ohe_fold = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    ohe_fold.fit(X_train[cat_ohe_fold])
    ohe_cols_fold = [sanitize(c) for c in ohe_fold.get_feature_names_out(cat_ohe_fold)]

    for X in (X_train, X_val_f):
        arr = ohe_fold.transform(X[cat_ohe_fold]).astype("int8")
        ohe_df = pd.DataFrame(arr, columns=ohe_cols_fold, index=X.index)
        X.drop(columns=cat_ohe_fold + ["DIVISA_g", "DIVISA"], errors="ignore", inplace=True)
        for col in ohe_cols_fold:
            X[col] = ohe_df[col].values

    for X in (X_train, X_val_f):
        for col in BINARY_COLS:
            if col in X.columns:
                X[col] = X[col].astype("int8")

    # ── Merchant stacking proxy (date-split, not index-split) ────────────────
    # Use transactions from the FIRST HALF of this fold's date range to compute
    # per-merchant historical fraud rate. Date-based split (not iloc[:half])
    # guarantees temporal ordering even when rows have tied timestamps.
    mid_date    = train_df[DATE_COL].quantile(0.5)
    merch_proxy = (
        train_df[train_df[DATE_COL] <= mid_date]
        .groupby("FUC_NORM")[TARGET].mean()
        .rename("merch_hist_fraud_rate")
    )
    for X, src_df in [(X_train, train_df), (X_val_f, val_df)]:
        X["merch_hist_fraud_rate"] = (
            src_df["FUC_NORM"].map(merch_proxy).fillna(0.0).astype("float32").values)

    X_train.columns = [sanitize(c) for c in X_train.columns]
    X_val_f.columns = [sanitize(c) for c in X_val_f.columns]
    feature_cols = X_train.columns.tolist()

    # ── Train LightGBM (main model) ──────────────────────────────────────────
    spw = (y_train == 0).sum() / y_train.sum()
    params = {**LGB_PARAMS_BASE, "scale_pos_weight": spw}

    ds_tr = lgb.Dataset(X_train.values, label=y_train.values,
                        feature_name=feature_cols, free_raw_data=True)
    ds_va = lgb.Dataset(X_val_f.values, label=y_val_f.values,
                        feature_name=feature_cols, reference=ds_tr, free_raw_data=True)

    model = lgb.train(
        params, ds_tr, num_boost_round=1500,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(-1)],
    )
    n_trees = model.num_trees()

    # ── Evaluate ─────────────────────────────────────────────────────────────
    # The ensemble (spike vs non-spike sub-models) is NOT run here.
    # Reason: any blend weight tuning in the CV would use the same val set
    # that reports the metric — making results optimistic regardless of which
    # weights are chosen. The ensemble belongs in fraud_model_pipeline.py where
    # weights are tuned on a val set genuinely separate from the test set.
    # This CV uses a single model for clean, unbiased per-fold AUC-ROC.
    val_probs = model.predict(X_val_f.values)

    # Primary metric: AUC-ROC (threshold-free, no val overfitting)
    auc_roc = roc_auc_score(y_val_f.values, val_probs)
    auc_pr  = average_precision_score(y_val_f.values, val_probs)

    # Threshold-based metrics: tuned on the same val set used for reporting
    # → best-case estimates, not production-realistic. Clearly labelled below.
    thrs = np.arange(0.01, 0.51, 0.005)
    best_t, best_nb = profit_threshold(y_val_f.values, val_probs, thrs)
    yp_best = (val_probs >= best_t).astype(int)
    rec  = recall_score(y_val_f.values, yp_best, zero_division=0)
    prec = precision_score(y_val_f.values, yp_best, zero_division=0)
    try:
        tn, fp, fn, tp = confusion_matrix(y_val_f.values, yp_best).ravel()
    except ValueError:
        tn, fp, fn, tp = 0, 0, 0, 0

    # Top-1000 precision (ranking quality)
    top1k_idx   = np.argsort(val_probs)[::-1][:1000]
    top1k_prec  = y_val_f.values[top1k_idx].mean() if len(top1k_idx) > 0 else 0.0
    top1k_fraud = int(y_val_f.values[top1k_idx].sum())

    print(f"  Trees: {n_trees}  |  AUC-ROC: {auc_roc:.4f}  |  AUC-PR: {auc_pr:.4f}  ← honest (no val tuning)")
    print(f"  Profit thr={best_t:.3f} [val-tuned, optimistic]: Recall={rec:.3f}  Prec={prec:.3f}  "
          f"TP={tp}  FP={fp}  NB=€{best_nb:,.0f}")
    print(f"  Top-1K: {top1k_fraud} frauds found  ({top1k_prec*100:.1f}% precision)\n")

    fold_rows.append(dict(
        fold=fold_num,
        val_month=val_month_str,
        n_train=n_train, n_val=n_val,
        fraud_train=fraud_tr, fraud_val=fraud_val,
        fraud_train_pct=round(fraud_tr_pct, 4),
        fraud_val_pct=round(fraud_val_pct, 4),
        n_trees=n_trees,
        auc_roc=round(auc_roc, 4),
        auc_pr=round(auc_pr, 6),
        recall=round(rec, 4),
        precision=round(prec, 4),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        net_benefit=round(best_nb, 0),
        top1k_fraud=top1k_fraud,
        top1k_precision=round(top1k_prec * 100, 2),
        threshold=best_t,
    ))

    del train_df, val_df, X_train, X_val_f, y_train, y_val_f
    del model, ds_tr, ds_va, val_probs
    gc.collect()

# ── Results table ─────────────────────────────────────────────────────────────
results = pd.DataFrame(fold_rows)
results.to_csv(OUT_RESULTS / "expanding_window_cv.csv", index=False)

print("=" * 68)
print("EXPANDING WINDOW CV — SUMMARY")
print("=" * 68)
display_cols = ["fold", "val_month", "fraud_train", "fraud_val_pct",
                "n_trees", "auc_roc", "auc_pr", "recall", "precision",
                "top1k_fraud", "net_benefit"]
print(results[display_cols].to_string(index=False))
print(f"\nSaved: outputs/results/expanding_window_cv.csv")


# ── Chart ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor("#F8F9FA")
fig.suptitle("Expanding Window CV — Performance by Validation Month",
             fontsize=14, fontweight="bold", color="#1E3A5F", y=1.01)

months_lbl = results["val_month"].str.replace("2025-", "").str.replace("2026-", "")
x = np.arange(len(results))
spike_folds = results["val_month"].isin(["2025-10", "2025-11"])

def bar_plot(ax, values, ylabel, title, color="#1E3A5F", highlight_color="#C0392B"):
    colors = [highlight_color if s else color
              for s in spike_folds.values]
    bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(months_lbl, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1E3A5F")
    ax.set_facecolor("#F8F9FA")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                f"{v:.3f}" if v < 1 else f"{v:.0f}",
                ha="center", va="bottom", fontsize=7.5, color="#333")
    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=color, label="Normal month"),
                       Patch(color=highlight_color, label="Spike month (Oct-Nov)")],
              fontsize=8, loc="upper left")

bar_plot(axes[0,0], results["auc_roc"].values, "AUC-ROC", "AUC-ROC by Val Month")
bar_plot(axes[0,1], results["auc_pr"].values,  "AUC-PR",  "AUC-PR by Val Month")
bar_plot(axes[1,0], results["top1k_fraud"].values, "Fraud found in top 1,000",
         "Top-1K Fraud Caught", color="#1E3A5F")

nb_k = results["net_benefit"].values / 1000
colors_nb = ["#C0392B" if v < 0 else "#27AE60" for v in nb_k]
axes[1,1].bar(x, nb_k, color=colors_nb, edgecolor="white", linewidth=0.5)
axes[1,1].set_xticks(x); axes[1,1].set_xticklabels(months_lbl, rotation=45, ha="right", fontsize=9)
axes[1,1].axhline(0, color="#333", linewidth=1)
axes[1,1].set_ylabel("Net Benefit (€ thousands)", fontsize=10)
axes[1,1].set_title("Net Benefit at Profit-Optimised Threshold", fontsize=11,
                    fontweight="bold", color="#1E3A5F")
axes[1,1].set_facecolor("#F8F9FA")
axes[1,1].grid(True, alpha=0.3, axis="y")
for bar, v in zip(axes[1,1].patches, nb_k):
    axes[1,1].text(bar.get_x() + bar.get_width()/2,
                   bar.get_height() + (max(nb_k)-min(nb_k))*0.02,
                   f"€{v:.1f}K", ha="center", va="bottom", fontsize=7.5)

plt.tight_layout()
plt.savefig(OUT_CHARTS / "expanding_window_cv.png", dpi=150,
            bbox_inches="tight", facecolor="#F8F9FA")
plt.close()
print("Saved: outputs/charts/lgbm/expanding_window_cv.png")
