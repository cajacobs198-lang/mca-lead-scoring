"""
src/api/app.py
--------------
FastAPI service for the MCA Lead Scoring Engine.

Endpoints:
  GET  /health               — Liveness check
  GET  /model/info           — Model metadata + performance metrics
  POST /score                — Score a batch of MCA leads (JSON)
  POST /score/csv            — Score from CSV upload
  GET  /leads/top            — Top N scored leads from SQLite
  GET  /leads/stats          — Portfolio-level scoring statistics
  GET  /underwriting/{lead}  — Detailed underwriting breakdown for one lead
"""
from __future__ import annotations

import io
import json
import pickle
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.features.engineer import MCAFeatureEngineer
from src.models.scorer import MCALeadScorer
from src.utils.config import PipelineConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

cfg = PipelineConfig()

app = FastAPI(
    title=cfg.api.get("title", "MCA Lead Scoring Engine"),
    version=cfg.api.get("version", "1.0.0"),
    description=(
        "AI-powered funding probability scoring for Merchant Cash Advance leads. "
        "Predicts fund probability using bank health, receivables, stacking position, "
        "FICO, and industry risk tier. Returns fundable / review / decline tier."
    ),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _load_model():
    path = cfg.model_artifact_path
    if not path.exists():
        raise RuntimeError(f"Model not found at {path}. Run training pipeline first.")
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    _model  = _load_model()
    _fe     = MCAFeatureEngineer(cfg)
    _scorer = MCALeadScorer(cfg, _model)
    logger.info("API: model loaded")
except Exception as e:
    logger.warning(f"API: model not loaded — {e}")
    _model = _scorer = None


# ── Schemas ──────────────────────────────────────────────────────────────────

class MCALeadInput(BaseModel):
    lead_id:                    Optional[str]   = Field(None,  example="MCA00001")
    business_name:              Optional[str]   = Field(None,  example="Sunrise Diner LLC")
    industry:                   str             = Field(...,   example="Restaurant / Food Service")
    state:                      str             = Field(...,   example="FL")
    time_in_business_months:    Optional[int]   = Field(None,  example=36)
    num_employees:              Optional[int]   = Field(None,  example=8)
    monthly_gross_receivables:  Optional[float] = Field(None,  example=48000)
    avg_daily_balance:          Optional[float] = Field(None,  example=6500)
    negative_balance_days_mo:   Optional[int]   = Field(None,  example=2)
    nsf_count_3mo:              Optional[int]   = Field(None,  example=1)
    bank_statement_months:      Optional[int]   = Field(None,  example=3)
    owner_fico:                 Optional[float] = Field(None,  example=635)
    prior_mca_count:            Optional[int]   = Field(None,  example=1)
    current_mca_balance:        Optional[float] = Field(None,  example=15000)
    mca_position:               Optional[int]   = Field(None,  example=2)
    prior_default_flag:         Optional[int]   = Field(None,  example=0)
    is_renewal:                 Optional[int]   = Field(None,  example=0)
    advance_amount_requested:   Optional[float] = Field(None,  example=50000)
    advance_amount_qualifying:  Optional[float] = Field(None,  example=45000)
    request_to_qualify_ratio:   Optional[float] = Field(None,  example=1.11)
    factor_rate_offered:        Optional[float] = Field(None,  example=1.28)
    iso_source:                 Optional[str]   = Field(None,  example="Broker - ABC Funding")
    advance_use_of_funds:       Optional[str]   = Field(None,  example="Working Capital")
    urgency_flag:               Optional[int]   = Field(None,  example=1)
    days_since_application:     Optional[int]   = Field(None,  example=2)
    industry_risk_tier:         Optional[str]   = Field(None,  example="B")
    funded:                     Optional[int]   = Field(None,  example=0)


class ScoredMCALead(BaseModel):
    lead_id:                   Optional[str]
    business_name:             Optional[str]
    industry:                  str
    state:                     str
    monthly_gross_receivables: Optional[float]
    owner_fico:                Optional[float]
    fund_probability:          float
    score_tier:                str
    underwriting_score:        Optional[float]


class BatchScoreRequest(BaseModel):
    leads: list[MCALeadInput]


class BatchScoreResponse(BaseModel):
    scored:        list[ScoredMCALead]
    count:         int
    model_version: str = "1.0.0"


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/model/info", tags=["System"])
def model_info():
    if not _model:
        raise HTTPException(503, "Model not loaded")
    clf = _model.named_steps["classifier"]
    metrics_path = cfg.output_path.parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return {
        "model_type":    type(clf).__name__,
        "n_estimators":  getattr(clf, "n_estimators", None),
        "learning_rate": getattr(clf, "learning_rate", None),
        "max_depth":     getattr(clf, "max_depth", None),
        "metrics":       metrics,
    }


@app.post("/score", response_model=BatchScoreResponse, tags=["Scoring"])
def score_leads(request: BatchScoreRequest):
    """Score a batch of MCA leads and return funding probability + tier."""
    if not _scorer:
        raise HTTPException(503, "Model not available. Run training pipeline first.")

    df = pd.DataFrame([lead.model_dump() for lead in request.leads])
    df = _fe.derive(df)
    scored = _scorer.score(df)

    results = []
    for _, row in scored.iterrows():
        results.append(ScoredMCALead(
            lead_id=row.get("lead_id"),
            business_name=row.get("business_name"),
            industry=row.get("industry", ""),
            state=row.get("state", ""),
            monthly_gross_receivables=row.get("monthly_gross_receivables"),
            owner_fico=row.get("owner_fico"),
            fund_probability=round(float(row["fund_probability"]), 4),
            score_tier=row["score_tier"],
            underwriting_score=row.get("underwriting_score"),
        ))
    return BatchScoreResponse(scored=results, count=len(results))


@app.post("/score/csv", tags=["Scoring"])
async def score_csv(file: UploadFile = File(...)):
    """Upload a CSV of MCA leads and receive scored JSON back."""
    if not _scorer:
        raise HTTPException(503, "Model not available.")
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(400, f"CSV parse error: {e}")
    df = _fe.derive(df)
    scored = _scorer.score(df)
    return {
        "count": len(scored),
        "scored": scored[["lead_id","business_name","industry","state",
                           "fund_probability","score_tier","underwriting_score"
                           ]].to_dict(orient="records")
    }


@app.get("/leads/top", tags=["Data"])
def top_leads(
    n:    int           = Query(20, ge=1, le=500),
    tier: Optional[str] = Query(None, description="fundable | review | decline"),
):
    """Retrieve top N scored leads from the SQLite output table."""
    db = cfg.db_path
    if not db.exists():
        raise HTTPException(404, "No scored leads found. Run pipeline first.")
    conn = sqlite3.connect(db)
    try:
        q = "SELECT * FROM scored_leads"
        params: list = []
        if tier:
            q += " WHERE score_tier = ?"; params.append(tier)
        q += " ORDER BY fund_probability DESC LIMIT ?"; params.append(n)
        df = pd.read_sql_query(q, conn, params=params)
    finally:
        conn.close()
    return {"count": len(df), "leads": df.to_dict(orient="records")}


@app.get("/leads/stats", tags=["Data"])
def portfolio_stats():
    """Portfolio-level statistics on the scored lead book."""
    db = cfg.db_path
    if not db.exists():
        raise HTTPException(404, "No data found. Run pipeline first.")
    conn = sqlite3.connect(db)
    try:
        df = pd.read_sql_query("SELECT * FROM scored_leads", conn)
    finally:
        conn.close()

    return {
        "total_leads":          len(df),
        "tier_breakdown":       df["score_tier"].value_counts().to_dict(),
        "avg_fund_probability": round(float(df["fund_probability"].mean()), 4),
        "avg_monthly_receivables": round(float(df["monthly_gross_receivables"].mean()), 0)
            if "monthly_gross_receivables" in df.columns else None,
        "avg_owner_fico":       round(float(df["owner_fico"].dropna().mean()), 1)
            if "owner_fico" in df.columns else None,
        "industry_mix":         df["industry"].value_counts().head(8).to_dict()
            if "industry" in df.columns else {},
        "iso_source_mix":       df["iso_source"].value_counts().to_dict()
            if "iso_source" in df.columns else {},
    }
