"""
fraud_agent.py
==============
OpenAI-powered fraud detection agent.
Uses function calling to invoke inference.py and reason about fraud risk
in natural language.

Usage:
    from fraud_agent import run_agent

    result = run_agent("Is this transaction suspicious?", context={"features": {...}})
    result = run_agent("Why was merchant 001251545 flagged?")
    result = run_agent("Prioritise these 5 alerts", context={"transactions": [...]})

Requires:
    OPENAI_API_KEY environment variable
"""

import json
import os
import tomllib
from pathlib import Path
from openai import OpenAI
from inference import score_transaction, score_merchant, explain_transaction, score_batch, daily_briefing

# Load secrets.toml if present — falls back to environment variable
_secrets_path = Path(__file__).parent / "secrets.toml"
if _secrets_path.exists():
    with open(_secrets_path, "rb") as _f:
        _secrets = tomllib.load(_f)
    os.environ.setdefault("OPENAI_API_KEY", _secrets.get("OPENAI_API_KEY", ""))

_client = None
MODEL   = "gpt-4o"

def _get_client():
    global _client
    if _client is None:
        _client = OpenAI()
    return _client

# ── Tool definitions (OpenAI function calling format) ──────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "score_transaction",
            "description": (
                "Score a single transaction for fraud risk. "
                "Call this when the user provides transaction features and wants a fraud probability, "
                "a flag decision, or a confidence level. "
                "Returns fraud_probability, flag (True/False), confidence (high/medium/low), "
                "and the decision threshold."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "features": {
                        "type": "object",
                        "description": (
                            "Dict of transaction feature values keyed by feature name. "
                            "Common keys: IMPORTE_EURO, is_mit, is_moto, is_foreign_issuer, "
                            "pan_denial_count, pan_denial_count_7d, pan_days_since_last_denial, "
                            "pan_days_since_last_tx, MARCA_TARJETA, SECTOR, tx_hour, is_night. "
                            "Missing features default to 0 or 'Unknown'."
                        ),
                        "additionalProperties": True,
                    }
                },
                "required": ["features"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_merchant",
            "description": (
                "Get the risk profile for a merchant from the merchant NN. "
                "Call this when the user asks about a specific merchant's risk level, "
                "flagging status, or how a merchant compares to others. "
                "Returns risk_score (0-1), is_high_risk (bool), and percentile."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fuc_norm": {
                        "type": "string",
                        "description": "Merchant ID (FUC_NORM), zero-padded to 9 digits.",
                    }
                },
                "required": ["fuc_norm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_transaction",
            "description": (
                "Explain why a transaction received a particular fraud score using SHAP feature contributions. "
                "Call this when the user asks why a transaction was flagged, what drove a score, "
                "or which features are most suspicious. "
                "Returns the top feature contributions with their direction and magnitude."
            ),
            "parameters": {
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
                    },
                },
                "required": ["features"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_batch",
            "description": (
                "Score multiple transactions at once and return ranked results. "
                "Call this when the user provides a list of transactions and wants to "
                "prioritise alerts, identify the most suspicious ones, or review a batch. "
                "More efficient than calling score_transaction repeatedly."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "transactions": {
                        "type": "array",
                        "description": "List of transaction feature dicts.",
                        "items": {"type": "object", "additionalProperties": True},
                    }
                },
                "required": ["transactions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "daily_briefing",
            "description": (
                "Generate a prioritised action list from today's flagged alerts. "
                "Groups alerts by merchant, ranks merchants by number of flagged transactions "
                "and average fraud probability, and recommends actions (BLOCK / INVESTIGATE / MONITOR). "
                "Call this when the analyst asks for a daily summary, what to action today, "
                "or which merchants need attention."
            ),
            "parameters": {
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
                    },
                },
                "required": ["alerts"],
            },
        },
    },
]


# ── Tool executor ──────────────────────────────────────────────────────────────

def _execute_tool(name: str, arguments: str) -> str:
    """Dispatch a tool call to inference.py and return a JSON string result."""
    try:
        inputs = json.loads(arguments)
        if name == "score_transaction":
            result = score_transaction(inputs["features"])
        elif name == "score_merchant":
            result = score_merchant(inputs["fuc_norm"])
        elif name == "explain_transaction":
            result = explain_transaction(inputs["features"], top_n=inputs.get("top_n", 8))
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
        context: Optional dict with extra data (features, transactions, fuc_norm, etc.)

    Returns:
        {
            "answer":     str   — the agent's final response,
            "tools_used": list  — names of tools called,
            "turns":      int   — number of agent turns,
        }
    """
    user_content = query
    if context:
        user_content += f"\n\nContext:\n```json\n{json.dumps(context, indent=2, default=str)}\n```"

    messages   = [
        {"role": "system",  "content": SYSTEM},
        {"role": "user",    "content": user_content},
    ]
    tools_used = []
    turns      = 0
    max_turns  = 10

    while turns < max_turns:
        turns += 1
        response = _get_client().chat.completions.create(
            model    = MODEL,
            messages = messages,
            tools    = TOOLS,
        )

        msg        = response.choices[0].message
        stop_reason = response.choices[0].finish_reason

        # Append assistant message
        messages.append(msg)

        # Done
        if stop_reason == "stop":
            return {
                "answer":     msg.content or "(no text response)",
                "tools_used": tools_used,
                "turns":      turns,
            }

        # Handle tool calls
        if stop_reason == "tool_calls" and msg.tool_calls:
            tool_results = []
            for tc in msg.tool_calls:
                tools_used.append(tc.function.name)
                result_str = _execute_tool(tc.function.name, tc.function.arguments)
                tool_results.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      result_str,
                })
            messages.extend(tool_results)
            continue

        break

    return {
        "answer":     "Agent reached turn limit without a final answer.",
        "tools_used": tools_used,
        "turns":      turns,
    }


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set.")
        print("Run: export OPENAI_API_KEY=your_key_here")
        raise SystemExit(1)

    print("Fraud Detection Agent (powered by GPT-4o)")
    print("=" * 50)
    print("Type your query (or 'quit' to exit).\n")

    if len(sys.argv) > 1:
        result = run_agent(" ".join(sys.argv[1:]))
        print(result["answer"])
        print(f"\n[Tools used: {result['tools_used']} | Turns: {result['turns']}]")
    else:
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
