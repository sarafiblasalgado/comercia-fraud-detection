"""
inference.py
============
Clean prediction interface for the Comercia fraud detection system.
This is the only file the agentic layer needs to import.
Swapping the underlying model means changing this file only — the agent is untouched.

Usage:
    from inference import score_transaction, score_merchant, explain_transaction

    result = score_transaction({"IMPORTE_EURO": 250.0, "FUC_NORM": "001251545", ...})
    merchant = score_merchant("001251545")
    why = explain_transaction({"IMPORTE_EURO": 250.0, ...})
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.special import expit, logit as sp_logit
from functools import lru_cache
from catboost import CatBoostClassifier, Pool

SCRIPT_DIR = Path(__file__).parent
MODELS_DIR = SCRIPT_DIR / "outputs" / "models"
FEATS_DIR  = SCRIPT_DIR / "outputs" / "features"

# ── Lazy loading — models loaded once on first call ───────────────────────────

@lru_cache(maxsize=1)
def _load_catboost():
    pkg = joblib.load(MODELS_DIR / "catboost_model.pkl")
    cal = joblib.load(MODELS_DIR / "catboost_calibration.pkl")
    return pkg, cal

@lru_cache(maxsize=1)
def _load_merchant_scores():
    df = pd.read_csv(FEATS_DIR / "merchant_nn_scores.csv")
    df["FUC_NORM"] = df["FUC_NORM"].astype(str).str.zfill(9)
    return df.set_index("FUC_NORM")["merchant_nn_score"].to_dict()

# ── Internal helpers ──────────────────────────────────────────────────────────

def _prior_adjust(prob: float, log_shift: float) -> float:
    logit = sp_logit(np.clip(prob, 1e-7, 1 - 1e-7))
    return float(expit(logit + log_shift))

def _build_pool(features: dict, feature_cols: list, cat_indices: list) -> Pool:
    """Build a CatBoost Pool from a feature dictionary."""
    row = {}
    for col in feature_cols:
        val = features.get(col, None)
        # CatBoost needs strings for categorical features
        if col in [feature_cols[i] for i in cat_indices]:
            row[col] = str(val) if val is not None else "Unknown"
        else:
            row[col] = float(val) if val is not None else 0.0
    df = pd.DataFrame([row], columns=feature_cols)
    return Pool(df, cat_features=cat_indices, feature_names=feature_cols)


# ── Public API ────────────────────────────────────────────────────────────────

def score_transaction(features: dict) -> dict:
    """
    Score a single transaction.

    Args:
        features: dict mapping feature names to values.
                  Must include the features in catboost_model.pkl feature_cols.
                  Missing features default to 0 (numeric) or 'Unknown' (categorical).

    Returns:
        {
            "fraud_probability": float,   # calibrated + prior-adjusted score
            "raw_score": float,           # pre-calibration ensemble score
            "flag": bool,                 # True if above threshold
            "confidence": str,            # "high" / "medium" / "low"
            "threshold": float,
        }
    """
    pkg, cal = _load_catboost()
    model_main  = pkg["model_main"]
    model_nons  = pkg["model_nonspike"]
    alpha       = pkg["alpha"]           # (main_weight, nonspike_weight)
    threshold   = pkg["threshold"]
    feature_cols= pkg["feature_cols"]
    cat_indices = pkg["cat_indices"]
    iso_cal     = cal["iso_cal"]
    log_shift   = cal["log_shift"]

    pool = _build_pool(features, feature_cols, cat_indices)
    raw  = (alpha[0] * model_main.predict_proba(pool)[0, 1]
          + alpha[1] * model_nons.predict_proba(pool)[0, 1])
    calibrated = float(iso_cal.predict([raw])[0])
    adjusted   = _prior_adjust(calibrated, log_shift)

    if adjusted >= threshold * 2:
        confidence = "high risk"
    elif adjusted >= threshold:
        confidence = "medium risk"
    else:
        confidence = "low risk"

    return {
        "fraud_probability": round(adjusted, 4),
        "raw_score":         round(float(raw), 4),
        "flag":              adjusted >= threshold,
        "confidence":        confidence,
        "threshold":         round(threshold, 4),
    }


def score_merchant(fuc_norm: str) -> dict:
    """
    Get the risk score for a merchant from the saved merchant NN scores.

    Args:
        fuc_norm: merchant ID (normalised, zero-padded to 9 digits).

    Returns:
        {
            "merchant_id": str,
            "risk_score": float,     # calibrated merchant NN score (0-1)
            "is_high_risk": bool,    # True if score >= 0.875 (trained threshold)
            "percentile": float,     # approximate percentile among all merchants
        }
    """
    scores = _load_merchant_scores()
    fuc    = str(fuc_norm).strip().zfill(9)
    score  = scores.get(fuc, None)

    if score is None:
        return {
            "merchant_id":  fuc,
            "risk_score":   None,
            "is_high_risk": None,
            "percentile":   None,
            "note":         "Merchant not found in scoring table — no transaction history.",
        }

    all_scores = np.array(list(scores.values()))
    percentile = float(np.mean(all_scores <= score) * 100)

    return {
        "merchant_id":  fuc,
        "risk_score":   round(float(score), 4),
        "is_high_risk": float(score) >= 0.875,
        "percentile":   round(percentile, 1),
    }


def explain_transaction(features: dict, top_n: int = 8) -> dict:
    """
    Return the top features driving the fraud score for a transaction.
    Uses CatBoost's native SHAP values (no external library needed).

    Args:
        features: same dict as score_transaction.
        top_n:    how many top features to return.

    Returns:
        {
            "fraud_probability": float,
            "top_factors": [
                {"feature": str, "value": any, "shap_contribution": float},
                ...
            ],
            "interpretation": str   # plain-English summary
        }
    """
    pkg, cal   = _load_catboost()
    model_main = pkg["model_main"]
    feature_cols = pkg["feature_cols"]
    cat_indices  = pkg["cat_indices"]

    pool = _build_pool(features, feature_cols, cat_indices)

    # SHAP values: shape [1, n_features + 1] (last col is the bias/expected value)
    shap = model_main.get_feature_importance(pool, type="ShapValues")[0]
    bias = shap[-1]
    contributions = shap[:-1]

    pairs = sorted(
        zip(feature_cols, contributions),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:top_n]

    top_factors = [
        {
            "feature":           feat,
            "value":             features.get(feat, None),
            "shap_contribution": round(float(contrib), 4),
            "direction":         "increases fraud risk" if contrib > 0 else "decreases fraud risk",
        }
        for feat, contrib in pairs
    ]

    # Plain-English summary of the top 3
    top3 = [f"{f['feature']}={f['value']} ({f['direction']})"
            for f in top_factors[:3]]
    interpretation = f"Top drivers: {'; '.join(top3)}."

    score_result = score_transaction(features)

    return {
        "fraud_probability": score_result["fraud_probability"],
        "flag":              score_result["flag"],
        "top_factors":       top_factors,
        "interpretation":    interpretation,
        "model_bias":        round(float(bias), 4),
    }


def daily_briefing(alerts: list[dict], merchant_threshold: float = 0.875) -> dict:
    """
    Summarise a day's flagged alerts grouped by merchant with recommended actions.

    Args:
        alerts: list of dicts, each with 'fuc_norm', 'fraud_probability',
                and optionally 'amount', 'transaction_id'.
        merchant_threshold: merchant NN score above which a merchant is high-risk.

    Returns:
        {
            "total_alerts": int,
            "merchants": [
                {
                    "merchant_id": str,
                    "n_alerts": int,
                    "avg_fraud_prob": float,
                    "max_fraud_prob": float,
                    "total_amount": float,
                    "merchant_risk_score": float | None,
                    "is_high_risk_merchant": bool,
                    "action": str   # "BLOCK" / "INVESTIGATE" / "MONITOR"
                },
                ...
            ],
            "summary": str,
        }
    """
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for alert in alerts:
        fuc = str(alert.get("fuc_norm", "unknown")).strip().zfill(9)
        groups[fuc].append(alert)

    merchant_summaries = []
    for fuc, txns in groups.items():
        probs  = [float(t.get("fraud_probability", 0)) for t in txns]
        amounts = [float(t.get("amount", 0)) for t in txns]
        merch  = score_merchant(fuc)
        m_score = merch.get("risk_score")
        is_hr   = bool(m_score and m_score >= merchant_threshold)

        avg_p = sum(probs) / len(probs)
        max_p = max(probs)

        if is_hr and max_p >= 0.05:
            action = "BLOCK"
        elif max_p >= 0.05 or len(txns) >= 3:
            action = "INVESTIGATE"
        else:
            action = "MONITOR"

        merchant_summaries.append({
            "merchant_id":           fuc,
            "n_alerts":              len(txns),
            "avg_fraud_prob":        round(avg_p, 4),
            "max_fraud_prob":        round(max_p, 4),
            "total_amount":          round(sum(amounts), 2),
            "merchant_risk_score":   round(m_score, 4) if m_score else None,
            "is_high_risk_merchant": is_hr,
            "action":                action,
        })

    merchant_summaries.sort(
        key=lambda x: (x["action"] == "BLOCK", x["n_alerts"], x["max_fraud_prob"]),
        reverse=True,
    )

    n_block   = sum(1 for m in merchant_summaries if m["action"] == "BLOCK")
    n_invest  = sum(1 for m in merchant_summaries if m["action"] == "INVESTIGATE")
    summary   = (
        f"{len(alerts)} alerts across {len(merchant_summaries)} merchants. "
        f"Recommended: {n_block} BLOCK, {n_invest} INVESTIGATE, "
        f"{len(merchant_summaries) - n_block - n_invest} MONITOR."
    )

    return {
        "total_alerts": len(alerts),
        "merchants":    merchant_summaries,
        "summary":      summary,
    }


def score_batch(transactions: list[dict]) -> list[dict]:
    """
    Score a list of transactions efficiently (single model call).
    Returns list of score dicts in the same order.
    """
    pkg, cal = _load_catboost()
    model_main   = pkg["model_main"]
    model_nons   = pkg["model_nonspike"]
    alpha        = pkg["alpha"]
    threshold    = pkg["threshold"]
    feature_cols = pkg["feature_cols"]
    cat_indices  = pkg["cat_indices"]
    iso_cal      = cal["iso_cal"]
    log_shift    = cal["log_shift"]

    rows = []
    for features in transactions:
        row = {}
        for col in feature_cols:
            val = features.get(col, None)
            if col in [feature_cols[i] for i in cat_indices]:
                row[col] = str(val) if val is not None else "Unknown"
            else:
                row[col] = float(val) if val is not None else 0.0
        rows.append(row)

    df   = pd.DataFrame(rows, columns=feature_cols)
    pool = Pool(df, cat_features=cat_indices, feature_names=feature_cols)

    raw  = (alpha[0] * model_main.predict_proba(pool)[:, 1]
          + alpha[1] * model_nons.predict_proba(pool)[:, 1])
    cal_probs = iso_cal.predict(raw)
    adj_probs = [_prior_adjust(p, log_shift) for p in cal_probs]

    results = []
    for p, r in zip(adj_probs, raw):
        confidence = "high risk" if p >= threshold * 2 else ("medium risk" if p >= threshold else "low risk")
        results.append({
            "fraud_probability": round(p, 4),
            "raw_score":         round(float(r), 4),
            "flag":              p >= threshold,
            "confidence":        confidence,
            "threshold":         round(threshold, 4),
        })
    return results


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading models...")

    # Minimal test with a dummy transaction
    test_tx = {
        "IMPORTE_EURO": 250.0,
        "amount_eur_abs": 250.0,
        "is_negative_amount": 0,
        "has_fx_discrepancy": 0,
        "is_mit": 1,
        "is_moto": 0,
        "tx_hour": 2,
        "tx_day_of_week": 1,
        "is_weekend": 0,
        "is_night": 1,
        "is_foreign_issuer": 1,
        "is_non_eea_issuer": 1,
        "is_non_euro": 0,
        "is_debit": 0,
        "MARCA_TARJETA": "MASTERCARD",
        "is_round_amount": 1,
        "pan_denial_count": 3,
        "pan_has_denial": 1,
        "pan_denial_count_7d": 2,
        "pan_denial_count_30d": 3,
        "pan_tx_count_hist": 12,
        "pan_tx_count_1d": 3,
        "pan_tx_count_7d": 5,
        "pan_tx_count_30d": 10,
        "pan_days_since_last_tx": 1,
        "pan_days_since_last_denial": 2,
        "SECTOR": "Hoteles",
        "PAIS_EMISOR": "Rusia",
        "LOCALIDAD": "MADRID",
        "SEGMENTO": "Hoteles",
    }

    print("\n--- score_transaction ---")
    result = score_transaction(test_tx)
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\n--- score_merchant ---")
    merchant = score_merchant("001251545")
    for k, v in merchant.items():
        print(f"  {k}: {v}")

    print("\n--- explain_transaction ---")
    explanation = explain_transaction(test_tx, top_n=5)
    print(f"  fraud_probability: {explanation['fraud_probability']}")
    print(f"  interpretation:    {explanation['interpretation']}")
    print("  top_factors:")
    for f in explanation["top_factors"]:
        print(f"    {f['feature']} = {f['value']}  →  {f['shap_contribution']:+.4f}")
