"""
src/ingestion/loader.py
------------------------
MCA Lead Ingestion Pipeline.

Responsibilities:
  - Load raw CSV (CRM / broker export)
  - Validate required MCA underwriting columns
  - Deduplicate on business_name + contact_email
  - Coerce types, parse dates
  - Apply MCA-specific hard-decline rules (pre-filter)
  - Persist cleaned snapshot → CSV + SQLite
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)

# MCA hard-decline criteria applied at ingestion
# These match real lender policies and remove unworkable leads early
HARD_DECLINE_RULES = {
    "time_in_business_months": 4,       # < 4 months → near-universal decline
    "monthly_gross_receivables": 5_000, # < $5k/mo → too small for most lenders
}


class MCAIngestionPipeline:
    """
    Load, validate, deduplicate, hard-filter, and persist raw MCA lead data.

    Usage:
        pipeline = MCAIngestionPipeline(config)
        df = pipeline.run()
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config

    def run(self) -> pd.DataFrame:
        logger.info("=== MCA Ingestion Stage: START ===")
        df = self._load_csv()
        df = self._validate_schema(df)
        df = self._parse_dates(df)
        df = self._deduplicate(df)
        df = self._coerce_types(df)
        df, n_declined = self._apply_hard_declines(df)
        self._persist_processed(df)
        self._persist_to_sqlite(df)
        logger.info(
            f"=== Ingestion COMPLETE — {len(df):,} qualified leads "
            f"({n_declined:,} hard-declined removed) ==="
        )
        return df

    # ── Private ─────────────────────────────────────────────────────────────

    def _load_csv(self) -> pd.DataFrame:
        path = self.cfg.raw_data_path
        if not path.exists():
            raise FileNotFoundError(
                f"Raw data not found at {path}. "
                "Run: python data/raw/generate_mca_leads.py"
            )
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} cols from {path}")
        return df

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        required = set(self.cfg.ingestion["required_columns"])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Required columns missing: {missing}")
        logger.info("Schema validation passed")
        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.cfg.ingestion.get("date_columns", []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        subset = self.cfg.ingestion.get("dedup_subset")
        before = len(df)
        df = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
        logger.info(f"Deduplication: removed {before - len(df):,} duplicates")
        return df

    def _coerce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [
            "monthly_gross_receivables", "avg_daily_balance", "negative_balance_days_mo",
            "nsf_count_3mo", "owner_fico", "time_in_business_months", "num_employees",
            "prior_mca_count", "current_mca_balance", "mca_position", "prior_default_flag",
            "is_renewal", "advance_amount_requested", "advance_amount_qualifying",
            "request_to_qualify_ratio", "factor_rate_offered", "urgency_flag",
            "days_since_application", "bank_statement_months", "funded",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Strip whitespace from strings
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(str).str.strip().replace("nan", None)

        return df

    def _apply_hard_declines(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Remove leads that fail universal hard-decline criteria.
        These are tracked in a separate SQLite table for reporting.
        """
        before = len(df)
        mask_keep = pd.Series(True, index=df.index)

        tib_min = HARD_DECLINE_RULES["time_in_business_months"]
        rev_min = HARD_DECLINE_RULES["monthly_gross_receivables"]

        if "time_in_business_months" in df.columns:
            mask_keep &= ~(df["time_in_business_months"].fillna(0) < tib_min)

        if "monthly_gross_receivables" in df.columns:
            mask_keep &= ~(df["monthly_gross_receivables"].fillna(0) < rev_min)

        if "industry_risk_tier" in df.columns:
            mask_keep &= ~(df["industry_risk_tier"] == "D")

        declined_df = df[~mask_keep].copy()
        declined_df["decline_reason"] = "hard_decline_at_ingestion"
        self._persist_declined(declined_df)

        df = df[mask_keep].reset_index(drop=True)
        n_declined = before - len(df)
        logger.info(
            f"Hard-decline filter: removed {n_declined:,} leads "
            f"(Tier D industry, TIB < {tib_min}mo, or revenue < ${rev_min:,})"
        )
        return df, n_declined

    def _persist_processed(self, df: pd.DataFrame) -> None:
        out = self.cfg.processed_data_path
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info(f"Processed data → {out}")

    def _persist_to_sqlite(self, df: pd.DataFrame) -> None:
        db = self.cfg.db_path
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db)
        try:
            df.to_sql("raw_leads", conn, if_exists="replace", index=False)
            logger.info(f"SQLite raw_leads → {db}")
        finally:
            conn.close()

    def _persist_declined(self, declined_df: pd.DataFrame) -> None:
        db = self.cfg.db_path
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db)
        try:
            declined_df.to_sql("hard_declined_leads", conn, if_exists="replace", index=False)
            logger.info(f"Hard-declined leads ({len(declined_df):,}) → SQLite")
        finally:
            conn.close()
