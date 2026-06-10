"""
api.py — Comercia Fraud Intelligence Platform
FastAPI wrapper around inference.py.

Run with the project venv:
    /Users/sarafibla/venvs/venv/bin/python api.py

Then open http://localhost:8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import warnings
warnings.filterwarnings("ignore")

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import uvicorn

from inference import (
    score_transaction,
    score_merchant,
    explain_transaction,
    daily_briefing,
    score_batch,
)

app = FastAPI(title="Comercia Fraud Intelligence Platform", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TransactionRequest(BaseModel):
    features: dict


class BatchRequest(BaseModel):
    transactions: list[dict]


class BriefingRequest(BaseModel):
    alerts: list[dict]
    merchant_threshold: float = 0.875


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


@app.post("/api/score")
def api_score(req: TransactionRequest):
    try:
        return score_transaction(req.features)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/explain")
def api_explain(req: TransactionRequest):
    try:
        return explain_transaction(req.features)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/merchant/{merchant_id}")
def api_merchant(merchant_id: str):
    try:
        return score_merchant(merchant_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch")
def api_batch(req: BatchRequest):
    try:
        return score_batch(req.transactions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/briefing")
def api_briefing(req: BriefingRequest):
    try:
        return daily_briefing(req.alerts, req.merchant_threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print("\n  Comercia Fraud Intelligence Platform")
    print("  ──────────────────────────────────────")
    print("  http://localhost:8000\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
