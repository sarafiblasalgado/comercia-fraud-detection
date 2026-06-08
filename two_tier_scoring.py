"""
two_tier_scoring.py
===================
Two-tier fraud detection architecture with CatBoost as Tier 2.

  Tier 1 — Merchant NN: flag high-risk merchants
  Tier 2 — CatBoost:   score only transactions at those merchants

Narrowing the scored universe raises fraud density → higher precision
without sacrificing global recall.

Run:  python two_tier_scoring.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, average_precision_score,
    recall_score, precision_score,
)
from scipy.special import expit, logit as sp_logit
from catboost import CatBoostClassifier, Pool
from pathlib import Path

SCRIPT_DIR   = Path(__file__).parent
CACHE_PATH   = SCRIPT_DIR / "outputs" / "features" / "merged_features_v2.parquet"
DATA_PATH    = SCRIPT_DIR / "outputs" / "features" / "merged_features_v2.csv"
MERCH_SCORES = SCRIPT_DIR / "outputs" / "features" / "merchant_nn_scores.csv"
OUT_RESULTS  = SCRIPT_DIR / "outputs" / "results"
OUT_CHARTS   = SCRIPT_DIR / "outputs" / "charts" / "catboost"
OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_CHARTS.mkdir(parents=True, exist_ok=True)

TRAIN_SIZE  = 0.80
VAL_SIZE    = 0.10
TARGET      = "IND_FRAUDE"
DATE_COL    = "FECHA_DT"
DROP_COLS   = ["OPE_ID", "FUC_NORM", "PAN"]
FRAUD_VAL   = 180.0
ALERT_COST  = 2.49
CAT_COLS    = ["SECTOR", "PAIS_EMISOR", "LOCALIDAD", "SEGMENTO", "MARCA_TARJETA", "DIVISA"]


def net_benefit(tp, fp):
    return tp * FRAUD_VAL - (tp + fp) * ALERT_COST


def vectorised_threshold(y_true, y_prob):
    """O(N log N) profit-optimal threshold via sort."""
    order  = np.argsort(-y_prob)
    y_s    = y_true[order].astype(np.int32)
    cum_tp = np.cumsum(y_s)
    k      = np.arange(1, len(y_s) + 1)
    nb_all = cum_tp * FRAUD_VAL - k * ALERT_COST
    best_k = int(np.argmax(nb_all))
    if best_k + 1 < len(y_prob):
        thr = float((y_prob[order[best_k]] + y_prob[order[best_k + 1]]) / 2)
    else:
        thr = float(y_prob[order[best_k]] * 0.999)
    return thr, float(nb_all[best_k])


def evaluate(y_true, y_prob, threshold, label=""):
    yp = (y_prob >= threshold).astype(int)
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
    except ValueError:
        tn, fp, fn, tp = len(y_true), 0, 0, 0
    rec  = recall_score(y_true, yp, zero_division=0)
    prec = precision_score(y_true, yp, zero_division=0)
    ap   = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else 0
    auc  = roc_auc_score(y_true, y_prob) if y_true.sum() > 0 and (y_true == 0).sum() > 0 else 0.5
    nb   = net_benefit(int(tp), int(fp))
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")
    print(f"  Universe: {len(y_true):,} txns  |  fraud: {int(y_true.sum())} ({y_true.mean()*100:.3f}%)")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Recall: {rec:.4f}   Precision: {prec:.4f}")
    print(f"  AUC-PR: {ap:.4f}   AUC-ROC:   {auc:.4f}")
    print(f"  TP={int(tp):,}  FP={int(fp):,}  FN={int(fn):,}")
    print(f"  Net benefit: €{nb:,.0f}")
    print(f"{'─'*55}")
    return dict(recall=rec, precision=prec, auc_pr=ap, auc_roc=auc,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                threshold=threshold, net_benefit=nb)


# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading data ...")
if CACHE_PATH.exists():
    df = pd.read_parquet(CACHE_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    print(f"  {len(df):,} rows (parquet cache)")
else:
    df = pd.read_csv(DATA_PATH, engine="pyarrow", low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df.sort_values(DATE_COL, inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  {len(df):,} rows (CSV)")

n       = len(df)
n_val   = int(n * (TRAIN_SIZE + VAL_SIZE))
test_df = df.iloc[n_val:].copy()
print(f"  Test set: {len(test_df):,} rows  fraud={test_df[TARGET].sum():,} ({test_df[TARGET].mean()*100:.3f}%)")
print(f"  Test period: {test_df[DATE_COL].min().date()} → {test_df[DATE_COL].max().date()}")


# ── Load merchant NN scores ───────────────────────────────────────────────────
merch_scores = pd.read_csv(MERCH_SCORES)
merch_scores["FUC_NORM"] = merch_scores["FUC_NORM"].astype(str).str.strip().str.zfill(9)
test_df["FUC_NORM_key"]  = test_df["FUC_NORM"].astype(str).str.strip().str.zfill(9)
test_df = test_df.merge(merch_scores, left_on="FUC_NORM_key", right_on="FUC_NORM",
                        how="left", suffixes=("", "_merch"))
test_df["merchant_nn_score"] = test_df["merchant_nn_score"].fillna(0.0)
test_df.drop(columns=["FUC_NORM_key"], inplace=True, errors="ignore")
print(f"  Merchant NN scores joined (coverage: {(test_df['merchant_nn_score']>0).mean()*100:.1f}%)")


# ── Load CatBoost artifacts ───────────────────────────────────────────────────
print("\nLoading CatBoost model artifacts ...")
cb_pkg   = joblib.load(SCRIPT_DIR / "outputs" / "models" / "catboost_model.pkl")
cb_cal   = joblib.load(SCRIPT_DIR / "outputs" / "models" / "catboost_calibration.pkl")

model_main   = cb_pkg["model_main"]
model_nons   = cb_pkg["model_nonspike"]
alpha        = cb_pkg["alpha"]
feature_cols = cb_pkg["feature_cols"]
cat_indices  = cb_pkg["cat_indices"]
iso_cal      = cb_cal["iso_cal"]
log_shift    = cb_cal["log_shift"]


def encode_and_score(subset_df):
    """Score a subset of transactions with the CatBoost ensemble."""
    X = subset_df.drop(
        columns=[TARGET, DATE_COL] + DROP_COLS + ["merchant_nn_score", "FUC_NORM_merch"],
        errors="ignore"
    ).copy()
    for col in CAT_COLS:
        if col in X.columns:
            X[col] = X[col].fillna("Unknown").astype(str)
    # align to trained feature set
    for col in feature_cols:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_cols]
    pool = Pool(X, cat_features=cat_indices, feature_names=feature_cols)
    raw  = alpha[0] * model_main.predict_proba(pool)[:, 1] \
         + alpha[1] * model_nons.predict_proba(pool)[:, 1]
    cal  = iso_cal.predict(raw)
    return expit(sp_logit(np.clip(cal, 1e-7, 1 - 1e-7)) + log_shift)


# ── BASELINE: single-tier ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("BASELINE — Single-tier CatBoost (no merchant filter)")
print("="*60)
y_test_all   = test_df[TARGET].values.astype(int)
probs_all    = encode_and_score(test_df)
thr_base, _  = vectorised_threshold(y_test_all, probs_all)
base_results = evaluate(y_test_all, probs_all, thr_base, "Baseline (all transactions)")


# ── TWO-TIER: sweep merchant NN thresholds ────────────────────────────────────
print("\n" + "="*60)
print("TWO-TIER — Sweeping Merchant NN thresholds")
print("="*60)

merch_thresholds = [0.95, 0.90, 0.875, 0.85, 0.80, 0.70, 0.60, 0.50]
tier2_rows = []

for merch_thr in merch_thresholds:
    mask      = test_df["merchant_nn_score"] >= merch_thr
    subset    = test_df[mask].copy()
    n_merch   = subset["FUC_NORM"].nunique() if "FUC_NORM" in subset.columns else 0
    n_txns    = len(subset)
    n_fraud   = int(subset[TARGET].sum())
    fraud_rate = n_fraud / n_txns * 100 if n_txns > 0 else 0

    print(f"\n  Merch NN ≥ {merch_thr:.3f} → {n_merch:,} merchants  "
          f"{n_txns:,} txns  {n_fraud:,} fraud ({fraud_rate:.3f}%)")

    if n_fraud < 5 or n_txns < 100:
        print("    SKIP: too few examples.")
        continue

    y_sub        = subset[TARGET].values.astype(int)
    p_sub        = encode_and_score(subset)
    thr_t2, nb_t2 = vectorised_threshold(y_sub, p_sub)

    yp           = (p_sub >= thr_t2).astype(int)
    tp           = int((yp & y_sub.astype(bool)).sum())
    fp           = int(yp.sum()) - tp
    rec          = recall_score(y_sub, yp, zero_division=0)
    prec         = precision_score(y_sub, yp, zero_division=0)
    recall_global = tp / max(y_test_all.sum(), 1)

    # merchant-level recall for this tier-2 config
    merch_df = pd.DataFrame({
        "fuc":     subset["FUC_NORM"].values,
        "fraud":   y_sub,
        "flagged": yp,
    })
    merch_df["tp"] = (merch_df["fraud"] == 1) & (merch_df["flagged"] == 1)
    n_fraud_merch    = merch_df[merch_df["fraud"] == 1]["fuc"].nunique()
    n_detected_merch = merch_df[merch_df["tp"]]["fuc"].nunique()
    merch_recall     = n_detected_merch / max(n_fraud_merch, 1)

    print(f"    CatBoost thr={thr_t2:.4f}  TP={tp}  FP={fp}  "
          f"Prec={prec:.4f}  Recall(global)={recall_global:.3f}  "
          f"MerchRecall={merch_recall:.3f}  NB=€{nb_t2:,.0f}")

    tier2_rows.append(dict(
        merch_thr=merch_thr,
        n_merchants=n_merch, n_txns=n_txns, fraud_in_scope=n_fraud,
        fraud_rate_pct=round(fraud_rate, 4),
        catboost_thr=round(thr_t2, 4),
        tp=tp, fp=fp,
        precision=round(prec, 4),
        recall_subset=round(rec, 4),
        recall_global=round(recall_global, 4),
        merchant_recall=round(merch_recall, 4),
        net_benefit=round(nb_t2, 0),
    ))

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUMMARY TABLE")
print("="*60)
df_res = pd.DataFrame(tier2_rows)
if len(df_res) > 0:
    print(df_res[["merch_thr", "n_merchants", "fraud_in_scope", "fraud_rate_pct",
                  "precision", "recall_global", "merchant_recall", "tp", "fp",
                  "net_benefit"]].to_string(index=False))

    best_row = df_res.loc[df_res["net_benefit"].idxmax()]
    print(f"\n  Best config:  merchant_thr={best_row['merch_thr']}")
    print(f"  Precision:    {best_row['precision']*100:.1f}%  "
          f"(baseline: {base_results['precision']*100:.1f}%)")
    print(f"  Global recall:{best_row['recall_global']*100:.1f}%  "
          f"(baseline: {base_results['recall']*100:.1f}%)")
    print(f"  Merch recall: {best_row['merchant_recall']*100:.1f}%")
    print(f"  Net benefit:  €{best_row['net_benefit']:,.0f}  "
          f"(baseline: €{base_results['net_benefit']:,.0f}  "
          f"| improvement: €{best_row['net_benefit']-base_results['net_benefit']:,.0f})")

df_res.to_csv(OUT_RESULTS / "two_tier_results.csv", index=False)
print(f"\nSaved: outputs/results/two_tier_results.csv")


# ── Chart ──────────────────────────────────────────────────────────────────────
if len(df_res) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle("Two-Tier Architecture: Merchant NN threshold sweep (CatBoost Tier 2)",
                 fontsize=13, fontweight="bold", color="#1E3A5F")

    x     = df_res["merch_thr"].values
    xtick = [f"{t:.2f}" for t in x]

    for ax in axes:
        ax.set_facecolor("#F8F9FA")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Merchant NN threshold", fontsize=10)
        ax.set_xticks(range(len(x)))
        ax.set_xticklabels(xtick, rotation=30)

    axes[0].plot(range(len(x)), df_res["precision"] * 100, color="#1E3A5F",
                 marker="o", lw=2.5, label="Two-tier")
    axes[0].axhline(base_results["precision"] * 100, color="#C0392B", lw=2,
                    linestyle="--", label=f"Baseline ({base_results['precision']*100:.1f}%)")
    axes[0].axhline(1.38, color="#27AE60", lw=1.5, linestyle=":",
                    label="Break-even (1.38%)")
    axes[0].set_ylabel("Precision (%)", fontsize=10)
    axes[0].set_title("Precision", fontsize=11, fontweight="bold", color="#1E3A5F")
    axes[0].legend(fontsize=8)

    axes[1].plot(range(len(x)), df_res["recall_global"] * 100, color="#E87722",
                 marker="o", lw=2.5, label="Two-tier (global recall)")
    axes[1].axhline(base_results["recall"] * 100, color="#C0392B", lw=2,
                    linestyle="--", label=f"Baseline ({base_results['recall']*100:.1f}%)")
    axes[1].set_ylabel("Global Recall (%)", fontsize=10)
    axes[1].set_title("Global Recall", fontsize=11, fontweight="bold", color="#1E3A5F")
    axes[1].legend(fontsize=8)

    colors_nb = ["#27AE60" if v >= 0 else "#C0392B" for v in df_res["net_benefit"]]
    axes[2].bar(range(len(x)), df_res["net_benefit"] / 1000, color=colors_nb,
                edgecolor="white", linewidth=0.5)
    axes[2].axhline(base_results["net_benefit"] / 1000, color="#C0392B", lw=2,
                    linestyle="--", label=f"Baseline (€{base_results['net_benefit']/1000:.0f}K)")
    axes[2].axhline(0, color="#333", lw=1)
    axes[2].set_ylabel("Net Benefit (€ thousands)", fontsize=10)
    axes[2].set_title("Net Benefit", fontsize=11, fontweight="bold", color="#1E3A5F")
    axes[2].legend(fontsize=8)
    axes[2].set_xticks(range(len(x)))
    axes[2].set_xticklabels(xtick, rotation=30)

    plt.tight_layout()
    plt.savefig(OUT_CHARTS / "two_tier_sweep.png", dpi=150,
                bbox_inches="tight", facecolor="#F8F9FA")
    plt.close()
    print("Saved: outputs/charts/catboost/two_tier_sweep.png")

print("\nDone.")
