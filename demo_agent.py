"""
demo_agent.py
=============
Scripted demonstration of the Comercia fraud detection agent.
Shows four realistic analyst workflows using the Claude-powered agent.

Run:
    python demo_agent.py

Requires ANTHROPIC_API_KEY to be set in your environment.
"""

import os
import json
import time
from fraud_agent import run_agent  # also loads secrets.toml

DIVIDER = "=" * 65


def show(title: str, query: str, context: dict | None, result: dict):
    print(f"\n{DIVIDER}")
    print(f"  DEMO {title}")
    print(DIVIDER)
    print(f"  Analyst: {query}")
    if context:
        print(f"  [Context provided: {list(context.keys())}]")
    print(f"\n  Agent ({result['turns']} turn(s), tools: {result['tools_used']}):")
    print()
    for line in result["answer"].splitlines():
        print(f"    {line}")
    print()


# ── Demo 1: Single suspicious transaction ────────────────────────────────────

demo1_query = (
    "Is this transaction suspicious? Should I flag it for review?"
)
demo1_context = {
    "features": {
        "IMPORTE_EURO": 850.0, "amount_eur_abs": 850.0,
        "is_mit": 1, "is_moto": 0,
        "tx_hour": 2, "tx_day_of_week": 6,
        "is_weekend": 1, "is_night": 1,
        "is_foreign_issuer": 1, "is_non_eea_issuer": 1, "is_non_euro": 0,
        "is_debit": 0, "is_round_amount": 0,
        "MARCA_TARJETA": "MASTERCARD", "DIVISA": "Euro",
        "SECTOR": "Hoteles", "PAIS_EMISOR": "Rusia",
        "LOCALIDAD": "MADRID", "SEGMENTO": "Hoteles",
        "SCORE_RIESGO": 80.0, "DOMEX": 0, "merchant_age_days": 90,
        "IS_MERCHANT_UNKNOWN": 0,
        "pan_denial_count": 9, "pan_has_denial": 1,
        "pan_denial_count_7d": 6, "pan_denial_count_30d": 9,
        "pan_days_since_last_denial": 0, "pan_days_since_last_tx": 0,
        "pan_tx_count_hist": 10, "pan_tx_count_1d": 4,
        "pan_tx_count_7d": 7, "pan_tx_count_30d": 10,
        "merchant_fraud_rate_hist": 0.08, "merchant_tx_count_hist": 120,
        "merchant_has_denials": 1, "merchant_denial_count": 15,
        "merchant_denial_count_30d": 8,
        "merchant_denial_amt_mean": 400.0, "merchant_denial_amt_max": 900.0,
        "merchant_avg_amt_hist": 200.0, "merchant_std_amt_hist": 100.0,
    }
}


# ── Demo 2: Explain a flagged transaction ────────────────────────────────────

demo2_query = (
    "TXN-00445 looks unusual — it's a late-night MOTO transaction with a non-EEA card "
    "at a new merchant with a high denial rate. Before I escalate, "
    "can you break down the main risk factors?"
)
demo2_context = {
    "transaction_id": "TXN-00445",
    "features": {
        "IMPORTE_EURO": 1200.0, "amount_eur_abs": 1200.0,
        "is_mit": 1, "is_moto": 1,
        "tx_hour": 23, "tx_day_of_week": 5,
        "is_weekend": 1, "is_night": 1,
        "is_foreign_issuer": 1, "is_non_eea_issuer": 1, "is_non_euro": 1,
        "is_debit": 0, "is_round_amount": 1,
        "MARCA_TARJETA": "MASTERCARD", "DIVISA": "USD",
        "SECTOR": "Agencias de viaje", "PAIS_EMISOR": "China",
        "LOCALIDAD": "MADRID", "SEGMENTO": "Agencias de viaje",
        "SCORE_RIESGO": 90.0, "DOMEX": 1, "merchant_age_days": 45,
        "IS_MERCHANT_UNKNOWN": 0,
        "pan_denial_count": 12, "pan_has_denial": 1,
        "pan_denial_count_7d": 8, "pan_denial_count_30d": 12,
        "pan_days_since_last_denial": 0, "pan_days_since_last_tx": 0,
        "pan_tx_count_hist": 8, "pan_tx_count_1d": 5,
        "pan_tx_count_7d": 8, "pan_tx_count_30d": 8,
        "merchant_fraud_rate_hist": 0.12, "merchant_tx_count_hist": 80,
        "merchant_has_denials": 1, "merchant_denial_count": 20,
        "merchant_denial_count_30d": 12,
        "merchant_denial_amt_mean": 600.0, "merchant_denial_amt_max": 1500.0,
        "merchant_avg_amt_hist": 350.0, "merchant_std_amt_hist": 200.0,
    }
}


# ── Demo 3: Daily briefing ───────────────────────────────────────────────────

demo3_query = (
    "It's Monday morning. Give me a prioritised action list "
    "for today's overnight alerts. What should I action first?"
)
demo3_context = {
    "alerts": [
        {"fuc_norm": "001251545", "fraud_probability": 0.031, "amount": 850},
        {"fuc_norm": "001251545", "fraud_probability": 0.045, "amount": 620},
        {"fuc_norm": "001251545", "fraud_probability": 0.028, "amount": 310},
        {"fuc_norm": "034805432", "fraud_probability": 0.019, "amount": 150},
        {"fuc_norm": "034805432", "fraud_probability": 0.022, "amount": 200},
        {"fuc_norm": "112233445", "fraud_probability": 0.009, "amount": 75},
    ]
}


# ── Demo 4: Compare two transactions ────────────────────────────────────────

demo4_query = (
    "I have two transactions from the same card at different merchants. "
    "Which is riskier and should I investigate the card itself?"
)
demo4_context = {
    "transactions": [
        {
            "transaction_id": "TX-A",
            "IMPORTE_EURO": 299.0, "is_mit": 1, "is_night": 0,
            "is_foreign_issuer": 1, "is_non_eea_issuer": 0,
            "DIVISA": "Euro", "MARCA_TARJETA": "VISA",
            "SECTOR": "Hoteles", "PAIS_EMISOR": "Francia",
            "LOCALIDAD": "BARCELONA", "SEGMENTO": "Hoteles",
            "SCORE_RIESGO": 30.0, "DOMEX": 0, "merchant_age_days": 800,
            "IS_MERCHANT_UNKNOWN": 0, "is_debit": 0, "is_moto": 0,
            "is_weekend": 0, "is_non_euro": 0, "is_round_amount": 0,
            "pan_denial_count": 1, "pan_has_denial": 1,
            "pan_denial_count_7d": 1, "pan_denial_count_30d": 1,
            "pan_days_since_last_denial": 5, "pan_days_since_last_tx": 2,
            "pan_tx_count_hist": 50, "pan_tx_count_1d": 1,
            "pan_tx_count_7d": 2, "pan_tx_count_30d": 6,
            "merchant_fraud_rate_hist": 0.005, "merchant_tx_count_hist": 2000,
            "merchant_has_denials": 0, "merchant_denial_count": 0,
            "merchant_denial_count_30d": 0,
            "merchant_denial_amt_mean": 0, "merchant_denial_amt_max": 0,
            "merchant_avg_amt_hist": 280.0, "merchant_std_amt_hist": 60.0,
        },
        {
            "transaction_id": "TX-B",
            "IMPORTE_EURO": 299.0, "is_mit": 1, "is_night": 1,
            "is_foreign_issuer": 1, "is_non_eea_issuer": 1,
            "DIVISA": "Euro", "MARCA_TARJETA": "VISA",
            "SECTOR": "Agencias de viaje", "PAIS_EMISOR": "Francia",
            "LOCALIDAD": "MADRID", "SEGMENTO": "Agencias de viaje",
            "SCORE_RIESGO": 70.0, "DOMEX": 1, "merchant_age_days": 60,
            "IS_MERCHANT_UNKNOWN": 0, "is_debit": 0, "is_moto": 1,
            "is_weekend": 1, "is_non_euro": 0, "is_round_amount": 0,
            "pan_denial_count": 1, "pan_has_denial": 1,
            "pan_denial_count_7d": 1, "pan_denial_count_30d": 1,
            "pan_days_since_last_denial": 5, "pan_days_since_last_tx": 2,
            "pan_tx_count_hist": 50, "pan_tx_count_1d": 1,
            "pan_tx_count_7d": 2, "pan_tx_count_30d": 6,
            "merchant_fraud_rate_hist": 0.09, "merchant_tx_count_hist": 90,
            "merchant_has_denials": 1, "merchant_denial_count": 10,
            "merchant_denial_count_30d": 6,
            "merchant_denial_amt_mean": 200.0, "merchant_denial_amt_max": 500.0,
            "merchant_avg_amt_hist": 280.0, "merchant_std_amt_hist": 90.0,
        },
    ]
}


# ── Run all demos ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # secrets.toml is loaded automatically by fraud_agent on import
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set.")
        print("Add it to secrets.toml or run: export OPENAI_API_KEY=your_key_here")
        raise SystemExit(1)

    print(f"\n{DIVIDER}")
    print("  COMERCIA FRAUD DETECTION — AGENT DEMO")
    print(f"  {DIVIDER}")
    print("  Powered by GPT-4o + CatBoost (AUC-ROC 0.936)")
    print(f"{DIVIDER}\n")

    demos = [
        ("1: Single transaction risk assessment", demo1_query, demo1_context),
        ("2: Explain a flagged transaction",      demo2_query, demo2_context),
        ("3: Daily briefing",                     demo3_query, demo3_context),
        ("4: Compare two transactions",           demo4_query, demo4_context),
    ]

    for title, query, context in demos:
        result = run_agent(query, context=context)
        show(title, query, context, result)
        time.sleep(1)   # avoid rate limiting

    print(f"{DIVIDER}")
    print("  Demo complete.")
    print(DIVIDER)
