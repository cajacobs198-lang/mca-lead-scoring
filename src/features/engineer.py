"""
src/features/engineer.py
-------------------------
MCA-specific feature engineering pipeline.

Domain-driven features:
  - receivables_tier          : Bucketed monthly volume (sizing proxy)
  - fico_tier                 : FICO bracket aligned to MCA lender appetite
  - tib_tier                  : Time-in-business milestone bucket
  - receivables_per_employee  : Revenue efficiency / business health
  - balance_to_receivables    : Avg daily balance vs monthly volume (liquidity)
  - debt_service_coverage     : Estimated ability to service MCA payments
  - mca_stack_risk_score      : Composite stacking risk (position, balance, count)
  - bank_health_score         : Composite bank quality (NSF, neg days, balance)
  - underwriting_score        : Holistic pre-model signal [0-1]
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)


class MCAFeatureEngineer:
    """
    Transforms cleaned MCA lead data into a model-ready feature matrix.

    Workflow:
        fe = MCAFeatureEngineer(config)
        df = fe.derive(df)
        X, y = fe.get_X_y(df)
        preprocessor = fe.build_preprocessor(X)
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config

    def derive(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Feature Engineering: deriving MCA-specific features...")
        df = df.copy()
        df = self._receivables_tier(df)
        df = self._fico_tier(df)
        df = self._tib_tier(df)
        df = self._receivables_per_employee(df)
        df = self._balance_to_receivables(df)
        df = self._debt_service_coverage(df)
        df = self._mca_stack_risk_score(df)
        df = self._bank_health_score(df)
        df = self._underwriting_score(df)
        logger.info(
            f"Feature Engineering: 9 derived features added — "
            "receivables_tier, fico_tier, tib_tier, receivables_per_employee, "
            "balance_to_receivables_ratio, debt_service_coverage, "
            "mca_stack_risk_score, bank_health_score, underwriting_score"
        )
        return df

    def get_X_y(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        target = self.cfg.model["target_column"]
        drop_cols = [c for c in self.cfg.features["drop_columns"] if c in df.columns]
        X = df.drop(columns=drop_cols + [target], errors="ignore")
        y = df[target].astype(int)
        logger.info(f"Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
        return X, y

    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        num_cols = [c for c in self.cfg.features["numeric_columns"] if c in X.columns]
        cat_cols = [c for c in self.cfg.features["categorical_columns"] if c in X.columns]

        # Catch any unaccounted truly-numeric columns
        accounted = set(num_cols + cat_cols)
        extra_num = [
            c for c in X.columns
            if c not in accounted and pd.api.types.is_numeric_dtype(X[c])
        ]
        num_cols += extra_num

        logger.info(f"Preprocessor: {len(num_cols)} numeric, {len(cat_cols)} categorical")

        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ])
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        return ColumnTransformer(
            transformers=[
                ("num", numeric_transformer,   num_cols),
                ("cat", categorical_transformer, cat_cols),
            ],
            remainder="drop",
        )

    # ── Derived features ─────────────────────────────────────────────────────

    def _receivables_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bucket monthly gross receivables into MCA sizing tiers."""
        bins   = self.cfg.features["receivables_bins"]
        labels = self.cfg.features["receivables_labels"]
        df["receivables_tier"] = pd.cut(
            df["monthly_gross_receivables"], bins=bins, labels=labels, right=False
        ).astype(str)
        df.loc[df["monthly_gross_receivables"].isna(), "receivables_tier"] = "unknown"
        return df

    def _fico_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bucket owner FICO aligned to MCA lender credit appetite."""
        bins   = self.cfg.features["fico_bins"]
        labels = self.cfg.features["fico_labels"]
        df["fico_tier"] = pd.cut(
            df["owner_fico"], bins=bins, labels=labels, right=False
        ).astype(str)
        df.loc[df["owner_fico"].isna(), "fico_tier"] = "unknown"
        return df

    def _tib_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Time-in-business milestone tiers.
        Lenders have hard cutoffs at 6mo, 1yr, 2yr, 5yr.
        """
        def tib_bucket(months):
            if pd.isna(months):     return "unknown"
            if months < 6:          return "under_6mo"
            if months < 12:         return "6to12mo"
            if months < 24:         return "1to2yr"
            if months < 60:         return "2to5yr"
            return "over_5yr"

        df["tib_tier"] = df["time_in_business_months"].apply(tib_bucket)
        return df

    def _receivables_per_employee(self, df: pd.DataFrame) -> pd.DataFrame:
        """Revenue efficiency — high value in service industries."""
        df["receivables_per_employee"] = (
            df["monthly_gross_receivables"] /
            df["num_employees"].replace(0, np.nan)
        ).round(0)
        return df

    def _balance_to_receivables(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Avg daily balance / monthly receivables.
        Low ratio → merchant spends everything, leaving little buffer.
        Lenders want to see ≥ 10% (0.10) retained.
        """
        df["balance_to_receivables_ratio"] = (
            df["avg_daily_balance"] /
            df["monthly_gross_receivables"].replace(0, np.nan)
        ).clip(0, 3).round(4)
        return df

    def _debt_service_coverage(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Estimated debt service coverage ratio.
        Approximates how many months of receivables would cover the MCA balance.
        DSC > 1.0 is generally healthy; < 0.5 is stressed.
        """
        df["debt_service_coverage"] = np.where(
            df["current_mca_balance"].fillna(0) > 0,
            (df["monthly_gross_receivables"].fillna(0) /
             df["current_mca_balance"].replace(0, np.nan)).clip(0, 10).round(3),
            10.0  # No existing balance → best possible DSC
        )
        return df

    def _mca_stack_risk_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite MCA stacking risk [0-1]. Higher = riskier.

        Factors:
          - mca_position    (2nd/3rd position = high risk)
          - prior_mca_count (more advances = more experienced / more stressed)
          - current_mca_balance relative to receivables
          - prior_default_flag
        """
        position_risk = np.clip((df["mca_position"].fillna(1) - 1) / 3, 0, 1)
        count_risk    = np.clip(df["prior_mca_count"].fillna(0) / 5, 0, 1)
        balance_risk  = np.clip(
            df["current_mca_balance"].fillna(0) /
            df["monthly_gross_receivables"].replace(0, np.nan).fillna(1), 0, 2
        ) / 2
        default_risk  = df["prior_default_flag"].fillna(0)

        df["mca_stack_risk_score"] = (
            0.35 * position_risk +
            0.25 * count_risk +
            0.25 * balance_risk +
            0.15 * default_risk
        ).round(4)
        return df

    def _bank_health_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite bank statement quality score [0-1]. Higher = healthier.

        Factors (all normalized to [0,1]):
          - NSF count in 3 months (0 NSFs = 1.0, ≥10 = 0.0)
          - Negative balance days per month (0 days = 1.0, ≥20 = 0.0)
          - Avg daily balance level (≥$20k = 1.0, $0 = 0.0)
          - Bank statement completeness (3+ months provided)
        """
        nsf_score     = 1 - np.clip(df["nsf_count_3mo"].fillna(5) / 10, 0, 1)
        neg_day_score = 1 - np.clip(df["negative_balance_days_mo"].fillna(5) / 20, 0, 1)
        balance_score = np.clip(df["avg_daily_balance"].fillna(0) / 20_000, 0, 1)
        stmt_score    = np.clip((df["bank_statement_months"].fillna(1) - 1) / 2, 0, 1)

        df["bank_health_score"] = (
            0.30 * nsf_score +
            0.30 * neg_day_score +
            0.25 * balance_score +
            0.15 * stmt_score
        ).round(4)
        return df

    def _underwriting_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Holistic pre-model underwriting signal [0-1].
        Combines all primary MCA underwriting dimensions into a single
        interpretable number. Useful for reporting even without ML.

        Not used as a model feature (leakage risk) — used in output reporting.
        """
        rev_score  = np.clip(df["monthly_gross_receivables"].fillna(0) / 80_000, 0, 1)
        fico_score = np.clip((df["owner_fico"].fillna(550) - 450) / 400, 0, 1)
        tib_score  = np.clip(df["time_in_business_months"].fillna(0) / 60, 0, 1)
        bank_score = df.get("bank_health_score", pd.Series(0.5, index=df.index)).fillna(0.5)
        stack_risk = df.get("mca_stack_risk_score", pd.Series(0, index=df.index)).fillna(0)
        renewal_boost = df["is_renewal"].fillna(0) * 0.05

        df["underwriting_score"] = (
            0.25 * rev_score +
            0.20 * fico_score +
            0.20 * tib_score +
            0.20 * bank_score +
            0.15 * (1 - stack_risk) +
            renewal_boost
        ).clip(0, 1).round(4)
        return df
