"""
src/models/scorer.py
--------------------
Applies trained pipeline to MCA leads → fund_probability + score_tier.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)

TIER_LABELS = {
    "fundable": "🟢 FUNDABLE",
    "review":   "🟡 REVIEW",
    "decline":  "🔴 DECLINE",
}


class MCALeadScorer:
    """
    Inference engine for MCA lead scoring.

    Usage:
        scorer = MCALeadScorer(config, model_pipeline)
        scored_df = scorer.score(df_with_features)
        scorer.save_output(scored_df)
    """

    def __init__(self, config: PipelineConfig, model_pipeline: Pipeline):
        self.cfg = config
        self.pipeline = model_pipeline

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Scoring {len(df):,} MCA leads...")

        drop_cols = [c for c in self.cfg.features["drop_columns"] if c in df.columns]
        target    = self.cfg.model["target_column"]
        X = df.drop(columns=drop_cols + [target], errors="ignore")

        proba = self.pipeline.predict_proba(X)[:, 1]

        result = df.copy()
        result[self.cfg.scoring["score_column"]] = proba.round(4)
        result["score_tier"] = result[self.cfg.scoring["score_column"]].apply(self._tier)

        counts = result["score_tier"].value_counts().to_dict()
        logger.info(
            f"Tiers — Fundable: {counts.get('fundable',0):,}  "
            f"Review: {counts.get('review',0):,}  "
            f"Decline: {counts.get('decline',0):,}"
        )
        return result

    def save_output(self, scored_df: pd.DataFrame) -> Path:
        out_cols = [c for c in self.cfg.scoring["output_columns"] if c in scored_df.columns]
        for col in ["fund_probability", "score_tier", "underwriting_score"]:
            if col not in out_cols and col in scored_df.columns:
                out_cols.append(col)

        out_df = (
            scored_df[out_cols]
            .sort_values("fund_probability", ascending=False)
            .reset_index(drop=True)
        )

        out_path = self.cfg.output_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        logger.info(f"Scored CSV → {out_path}")

        conn = sqlite3.connect(self.cfg.db_path)
        try:
            out_df.to_sql("scored_leads", conn, if_exists="replace", index=False)
            logger.info(f"SQLite scored_leads updated")
        finally:
            conn.close()

        return out_path

    def _tier(self, score: float) -> str:
        t = self.cfg.scoring["tier_thresholds"]
        if score >= t["fundable"]: return "fundable"
        if score >= t["review"]:   return "review"
        return "decline"
