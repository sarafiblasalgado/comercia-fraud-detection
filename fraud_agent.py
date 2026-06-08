"""
fraud_agent.py
==============
Claude-powered fraud detection agent.
Uses tool_use to call inference.py functions and reason about fraud risk
in natural language.

Usage:
    from fraud_agent import run_agent

    result = run_agent("Is this transaction suspicious?", context={"features": {...}})
    result = run_agent("Why was merchant 001251545 flagged?")
    result = run_agent("Prioritise these 5 alerts", context={"transactions": [...]})
"""

import json
import anthropic
from inference import score_transaction, score_merchant, explain_transaction, score_batch, daily_briefing

client = anthropic.Anthropic()
MODEL  = "claude-opus-4-8"

# ── Tool definitions ───────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "score_transaction",
        "description": (
            "Score a single transaction for fraud risk. "
            "Call this when the user provides transaction features and wants a fraud probability, "
            "a flag decision, or a confidence level. "
            "Returns fraud_probability, flag (True/False), confidence (high/medium/low), "
            "and the decision threshold."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "features": {
                    "type": "object",
                    "description": (
                        "Dict of transaction feature values keyed by feature name. "
                        "Common keys: IMPORTE_EURO, is_mit, is_moto, is_foreign_issuer, "
                        "pan_denial_count, pan_denial_count_7d, MARCA_TARJETA, SECTOR, "
                        "pan_tx_count_1d, tx_hour, is_night. "
                        "Missing features default to 0 or 'Unknown'."
                    ),
                    "additionalProperties": True,
                }
            },
            "required": ["features"],
            "additionalProperties": False,
        },
    },
    {
        "name": "score_merchant",
        "description": (
            "Get the risk profile for a merchant from the merchant NN. "
            "Call this when the user asks about a specific merchant's risk level, "
            "flagging status, or how a merchant compares to others. "
            "Returns risk_score (0-1), is_high_risk (bool), and percentile."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "fuc_norm": {
                    "type": "string",
                    "description": "Merchant ID (FUC_NORM), zero-padded to 9 digits.",
                }
            },
            "required": ["fuc_norm"],
            "additionalProperties": False,
        },
    },
    {
        "name": "explain_transaction",
        "description": (
            "Explain why a transaction received a particular fraud score using SHAP feature contributions. "
            "Call this when the user asks why a transaction was flagged, what drove a score, "
            "or which features are most suspicious. "
            "Returns the top feature contributions with their direction and magnitude."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "features": {
                    "type": "object",
                    "description": "Same feature dict as score_transaction.",
                    "additionalProperties": True,
                },
                "top_n": {
                    "type": "integer",
                    "description": "Number of top features to return (default 8).",
                    "default": 8,
                },
            },
            "required": ["features"],
            "additionalProperties": False,
        },
    },
    {
        "name": "score_batch",
        "description": (
            "Score multiple transactions at once and return ranked results. "
            "Call this when the user provides a list of transactions and wants to "
            "prioritise alerts, identify the most suspicious ones, or review a batch. "
            "More efficient than calling score_transaction repeatedly."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "transactions": {
                    "type": "array",
                    "description": "List of transaction feature dicts.",
                    "items": {"type": "object", "additionalProperties": True},
                }
            },
            "required": ["transactions"],
            "additionalProperties": False,
        },
    },
    {
        "name": "daily_briefing",
        "description": (
            "Generate a prioritised action list from today's flagged alerts. "
            "Groups alerts by merchant, ranks merchants by number of flagged transactions "
            "and average fraud probability, and recommends actions (block / investigate / monitor). "
            "Call this when the analyst asks for a daily summary, what to action today, "
            "or which merchants need attention."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "alerts": {
                    "type": "array",
                    "description": (
                        "List of flagged transaction dicts. Each must include "
                        "'fuc_norm' (merchant ID), 'fraud_probability', and optionally "
                        "'amount', 'transaction_id'."
                    ),
                    "items": {"type": "object", "additionalProperties": True},
                },
                "merchant_threshold": {
                    "type": "number",
                    "description": "Merchant NN score threshold for high-risk flag (default 0.875).",
                    "default": 0.875,
                },
            },
            "required": ["alerts"],
            "additionalProperties": False,
        },
    },
]

# ── Tool executor ──────────────────────────────────────────────────────────────

def _execute_tool(name: str, inputs: dict) -> str:
    """Dispatch a tool call to inference.py and return a JSON string result."""
    try:
        if name == "score_transaction":
            result = score_transaction(inputs["features"])
        elif name == "score_merchant":
            result = score_merchant(inputs["fuc_norm"])
        elif name == "explain_transaction":
            result = explain_transaction(
                inputs["features"],
                top_n=inputs.get("top_n", 8),
            )
        elif name == "score_batch":
            scores  = score_batch(inputs["transactions"])
            indexed = [{"index": i, **s} for i, s in enumerate(scores)]
            indexed.sort(key=lambda x: x["fraud_probability"], reverse=True)
            result  = {"ranked_alerts": indexed, "total": len(indexed)}
        elif name == "daily_briefing":
            result = daily_briefing(
                inputs["alerts"],
                merchant_threshold=inputs.get("merchant_threshold", 0.875),
            )
        else:
            result = {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        result = {"error": str(exc)}

    return json.dumps(result, default=str)


# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM = """You are a fraud detection analyst assistant for Comercia's MIT/MOTO transaction system.

You have access to five tools:
- score_transaction: get a fraud probability and flag decision for a transaction
- score_merchant: get a merchant's risk profile and percentile
- explain_transaction: get SHAP feature contributions explaining a score
- score_batch: score and rank multiple transactions at once
- daily_briefing: summarise a day's flagged alerts grouped by merchant and risk level

When answering:
- Be concise and direct — the analyst team is busy
- Lead with the actionable conclusion (flagged / not flagged / escalate / monitor)
- Quote specific numbers (fraud probability, percentile, threshold)
- Highlight the top 2-3 drivers when explaining a score
- For batches, give a ranked summary — don't list every transaction
- For merchant decisions: catching even one TP triggers a full review that blocks
  all remaining fraud at that merchant — so merchant-level recall is the headline metric

Economic context:
- Alert cost: €2.49 per transaction reviewed (confirmed by Comercia)
- Average fraud value: €180 per case (business cost, not just transaction amount)
- Break-even precision: 1.38% — well below our operating precision of ~4%
- The merchant NN threshold is 0.875 (high-risk merchant flag)
- Two-tier mode: score merchant NN first, then CatBoost only on flagged merchants"""


# ── Agent loop ─────────────────────────────────────────────────────────────────

def run_agent(query: str, context: dict | None = None) -> dict:
    """
    Run the fraud detection agent on a natural-language query.

    Args:
        query:   Natural language question or instruction.
        context: Optional dict with extra data.
                 Keys: 'features' (transaction dict), 'transactions' (list),
                       'fuc_norm' (merchant ID), 'transaction_id' (label).

    Returns:
        {
            "answer":    str   — the agent's final response,
            "tools_used": list — names of tools called,
            "turns":     int   — number of agent turns,
        }
    """
    # Build the initial user message, injecting any provided context
    user_content = query
    if context:
        user_content += f"\n\nContext:\n```json\n{json.dumps(context, indent=2, default=str)}\n```"

    messages      = [{"role": "user", "content": user_content}]
    tools_used    = []
    turns         = 0
    max_turns     = 10   # safety cap

    while turns < max_turns:
        turns += 1
        response = client.messages.create(
            model      = MODEL,
            max_tokens = 4096,
            thinking   = {"type": "adaptive"},
            system     = SYSTEM,
            tools      = TOOLS,
            messages   = messages,
        )

        # Append the assistant's full response (preserves tool_use blocks)
        messages.append({"role": "assistant", "content": response.content})

        # Done — extract the final text answer
        if response.stop_reason == "end_turn":
            answer = next(
                (block.text for block in response.content if block.type == "text"),
                "(no text response)",
            )
            return {
                "answer":     answer,
                "tools_used": tools_used,
                "turns":      turns,
            }

        # Handle tool calls
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                tools_used.append(block.name)
                result_str = _execute_tool(block.name, block.input)
                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     result_str,
                })

            messages.append({"role": "user", "content": tool_results})
            continue

        # Unexpected stop reason
        break

    return {
        "answer":     "Agent reached turn limit without a final answer.",
        "tools_used": tools_used,
        "turns":      turns,
    }


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("Fraud Detection Agent")
    print("=" * 50)
    print("Type your query (or 'quit' to exit).\n")

    # Quick demo queries if no args
    demo_queries = [
        (
            "Is this transaction suspicious? It's a €250 MIT transaction at night "
            "by a foreign card that was denied 3 times this week.",
            {
                "features": {
                    "IMPORTE_EURO":          250.0,
                    "amount_eur_abs":        250.0,
                    "is_mit":                1,
                    "is_moto":               0,
                    "is_night":              1,
                    "is_foreign_issuer":     1,
                    "is_non_eea_issuer":     1,
                    "pan_denial_count":      5,
                    "pan_denial_count_7d":        3,
                    "pan_has_denial":             1,
                    "pan_days_since_last_tx":     1,
                    "pan_days_since_last_denial": 2,
                    "is_round_amount":            1,
                    "tx_hour":                    2,
                    "MARCA_TARJETA":              "MASTERCARD",
                    "SECTOR":                "Hoteles",
                    "pan_tx_count_1d":       3,
                    "pan_tx_count_7d":       5,
                }
            },
        ),
        ("What is the risk profile of merchant 001251545?", None),
    ]

    if len(sys.argv) > 1:
        # Single query from command line
        result = run_agent(" ".join(sys.argv[1:]))
        print(result["answer"])
        print(f"\n[Tools used: {result['tools_used']} | Turns: {result['turns']}]")
    else:
        # Interactive loop
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in ("quit", "exit", "q"):
                break

            result = run_agent(user_input)
            print(f"\nAgent: {result['answer']}")
            print(f"[Tools: {result['tools_used']} | Turns: {result['turns']}]\n")
