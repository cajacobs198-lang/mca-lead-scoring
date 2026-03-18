"""
tests/test_all.py
-----------------
Comprehensive test suite for the MCA Lead Scoring Engine.
Covers ingestion, feature engineering, model training, and scoring.
"""
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.utils.config import PipelineConfig
from src.features.engineer import MCAFeatureEngineer
from src.models.trainer import MCALeadScoringTrainer
from src.models.scorer import MCALeadScorer


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    industries = rng.choice([
        "Restaurant / Food Service", "Healthcare / Medical",
        "Construction / Contractor", "Retail (General)", "Auto Repair",
    ], n)
    tiers = ["B" if i in ("Restaurant / Food Service","Auto Repair","Retail (General)","Construction / Contractor") else "A"
             for i in industries]
    return pd.DataFrame({
        "lead_id":                      [f"MCA{i:05d}" for i in range(n)],
        "business_name":                [f"Biz {i}" for i in range(n)],
        "owner_name":                   [f"Owner {i}" for i in range(n)],
        "contact_email":                [f"o{i}@biz{i}.com" for i in range(n)],
        "phone":                        ["555-1234"] * n,
        "state":                        rng.choice(["FL","TX","NY"], n),
        "industry":                     industries,
        "industry_risk_tier":           tiers,
        "time_in_business_months":      rng.integers(6, 120, n),
        "num_employees":                rng.integers(1, 30, n),
        "monthly_gross_receivables":    rng.integers(10_000, 150_000, n).astype(float),
        "avg_daily_balance":            rng.integers(2_000, 25_000, n).astype(float),
        "negative_balance_days_mo":     rng.integers(0, 10, n),
        "nsf_count_3mo":                rng.integers(0, 5, n),
        "bank_statement_months":        rng.choice([1,2,3,4], n),
        "owner_fico":                   rng.integers(520, 780, n).astype(float),
        "prior_mca_count":              rng.integers(0, 3, n),
        "current_mca_balance":          rng.integers(0, 60_000, n).astype(float),
        "mca_position":                 rng.integers(1, 3, n),
        "prior_default_flag":           rng.integers(0, 2, n),
        "is_renewal":                   rng.integers(0, 2, n),
        "advance_amount_requested":     rng.integers(10_000, 100_000, n).astype(float),
        "advance_amount_qualifying":    rng.integers(10_000, 90_000, n).astype(float),
        "request_to_qualify_ratio":     rng.uniform(0.5, 2.5, n).round(3),
        "factor_rate_offered":          rng.uniform(1.15, 1.50, n).round(3),
        "iso_source":                   rng.choice(["Internal (Direct)","Broker - ABC Funding","Referral Partner"], n),
        "advance_use_of_funds":         rng.choice(["Working Capital","Equipment Purchase","Payroll"], n),
        "urgency_flag":                 rng.integers(0, 2, n),
        "days_since_application":       rng.integers(0, 20, n),
        "submitted_at":                 ["2024-06-01"] * n,
        "funded":                       rng.integers(0, 2, n),
    })


@pytest.fixture
def cfg(tmp_path):
    c = PipelineConfig()
    c._cfg["paths"]["raw_data"]       = str(tmp_path / "leads.csv")
    c._cfg["paths"]["processed_data"] = str(tmp_path / "processed.csv")
    c._cfg["paths"]["database"]       = str(tmp_path / "leads.db")
    c._cfg["paths"]["output"]         = str(tmp_path / "scored.csv")
    c._cfg["paths"]["model_artifact"] = str(tmp_path / "model.pkl")
    c._cfg["model"]["n_iter"]  = 2
    c._cfg["model"]["cv_folds"] = 2
    return c


@pytest.fixture
def clean_df():
    return make_df(200)


@pytest.fixture
def fe(cfg):
    return MCAFeatureEngineer(cfg)


@pytest.fixture
def prepared(cfg, clean_df):
    fe = MCAFeatureEngineer(cfg)
    df = fe.derive(clean_df)
    X, y = fe.get_X_y(df)
    prep = fe.build_preprocessor(X)
    return df, X, y, prep, fe


# ── Ingestion Tests ───────────────────────────────────────────────────────────

class TestIngestion:
    def test_dedup_removes_duplicates(self, cfg, tmp_path):
        from src.ingestion.loader import MCAIngestionPipeline
        df = make_df(50)
        dupes = df.head(10)
        pd.concat([df, dupes], ignore_index=True).to_csv(tmp_path / "leads.csv", index=False)
        result = MCAIngestionPipeline(cfg).run()
        assert len(result) <= 50

    def test_hard_decline_removes_tier_d(self, cfg, tmp_path):
        from src.ingestion.loader import MCAIngestionPipeline
        df = make_df(40)
        df.loc[:4, "industry_risk_tier"] = "D"
        df.loc[:4, "industry"] = "Cannabis / CBD"
        df.to_csv(tmp_path / "leads.csv", index=False)
        result = MCAIngestionPipeline(cfg).run()
        assert "D" not in result["industry_risk_tier"].values

    def test_hard_decline_low_tib(self, cfg, tmp_path):
        from src.ingestion.loader import MCAIngestionPipeline
        df = make_df(40)
        df.loc[:4, "time_in_business_months"] = 2
        df.to_csv(tmp_path / "leads.csv", index=False)
        result = MCAIngestionPipeline(cfg).run()
        assert (result["time_in_business_months"] >= 4).all()

    def test_missing_required_cols_raises(self, cfg, tmp_path):
        from src.ingestion.loader import MCAIngestionPipeline
        df = make_df(20).drop(columns=["funded"])
        df.to_csv(tmp_path / "leads.csv", index=False)
        with pytest.raises(ValueError, match="Required columns missing"):
            MCAIngestionPipeline(cfg).run()

    def test_sqlite_tables_created(self, cfg, tmp_path):
        from src.ingestion.loader import MCAIngestionPipeline
        make_df(20).to_csv(tmp_path / "leads.csv", index=False)
        MCAIngestionPipeline(cfg).run()
        conn = sqlite3.connect(tmp_path / "leads.db")
        tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
        conn.close()
        assert "raw_leads" in tables


# ── Feature Engineering Tests ─────────────────────────────────────────────────

class TestFeatureEngineer:
    def test_all_derived_columns_present(self, fe, clean_df):
        result = fe.derive(clean_df)
        for col in ["receivables_tier","fico_tier","tib_tier",
                    "receivables_per_employee","balance_to_receivables_ratio",
                    "debt_service_coverage","mca_stack_risk_score",
                    "bank_health_score","underwriting_score"]:
            assert col in result.columns, f"Missing: {col}"

    def test_bank_health_score_range(self, fe, clean_df):
        df = fe.derive(clean_df)
        assert df["bank_health_score"].between(0, 1).all()

    def test_mca_stack_risk_range(self, fe, clean_df):
        df = fe.derive(clean_df)
        assert df["mca_stack_risk_score"].between(0, 1).all()

    def test_underwriting_score_range(self, fe, clean_df):
        df = fe.derive(clean_df)
        assert df["underwriting_score"].between(0, 1).all()

    def test_tib_tier_covers_all_buckets(self, fe):
        df = make_df(10).copy()
        df["time_in_business_months"] = [0, 3, 6, 9, 12, 18, 24, 36, 60, 120]
        df = fe.derive(df)
        assert "under_6mo" in df["tib_tier"].values
        assert "6to12mo"   in df["tib_tier"].values
        assert "over_5yr"  in df["tib_tier"].values

    def test_no_target_in_X(self, fe, clean_df):
        df = fe.derive(clean_df)
        X, y = fe.get_X_y(df)
        assert "funded" not in X.columns
        assert len(X) == len(y)

    def test_preprocessor_no_nan_output(self, fe, clean_df):
        df = fe.derive(clean_df)
        X, _ = fe.get_X_y(df)
        prep = fe.build_preprocessor(X)
        out = prep.fit_transform(X)
        assert not np.isnan(out).any()

    def test_high_nsf_lowers_bank_health(self, fe):
        df_low  = make_df(5); df_low["nsf_count_3mo"]  = 0;  df_low["negative_balance_days_mo"] = 0
        df_high = make_df(5); df_high["nsf_count_3mo"] = 15; df_high["negative_balance_days_mo"] = 18
        low_score  = fe.derive(df_low)["bank_health_score"].mean()
        high_score = fe.derive(df_high)["bank_health_score"].mean()
        assert low_score > high_score, "Low NSF should produce higher bank health score"


# ── Model Tests ───────────────────────────────────────────────────────────────

class TestTrainerAndScorer:
    def test_train_returns_valid_metrics(self, cfg, prepared):
        _, X, y, prep, _ = prepared
        trainer = MCALeadScoringTrainer(cfg, prep)
        metrics = trainer.train(X, y)
        assert 0 <= metrics["roc_auc"] <= 1
        assert 0 <= metrics["f1"]      <= 1
        assert "confusion_matrix" in metrics

    def test_model_serializes_and_loads(self, cfg, prepared):
        _, X, y, prep, _ = prepared
        trainer = MCALeadScoringTrainer(cfg, prep)
        trainer.train(X, y)
        path = trainer.save()
        assert path.exists()
        loaded = MCALeadScoringTrainer.load(path)
        preds = loaded.predict_proba(X[:5])
        assert preds.shape == (5, 2)

    def test_feature_importances_sum_to_one(self, cfg, prepared):
        _, X, y, prep, _ = prepared
        trainer = MCALeadScoringTrainer(cfg, prep)
        trainer.train(X, y)
        imp = trainer.get_feature_importance(X)
        assert abs(imp["importance"].sum() - 1.0) < 0.01

    def test_scores_in_0_1_range(self, cfg, prepared):
        df, X, y, prep, _ = prepared
        trainer = MCALeadScoringTrainer(cfg, prep)
        trainer.train(X, y)
        trainer.save()
        pipeline = MCALeadScoringTrainer.load(cfg.model_artifact_path)
        scorer = MCALeadScorer(cfg, pipeline)
        scored = scorer.score(df)
        assert scored["fund_probability"].between(0, 1).all()

    def test_score_tiers_valid(self, cfg, prepared):
        df, X, y, prep, _ = prepared
        trainer = MCALeadScoringTrainer(cfg, prep)
        trainer.train(X, y)
        trainer.save()
        pipeline = MCALeadScoringTrainer.load(cfg.model_artifact_path)
        scorer = MCALeadScorer(cfg, pipeline)
        scored = scorer.score(df)
        assert set(scored["score_tier"].unique()).issubset({"fundable","review","decline"})

    def test_output_csv_written(self, cfg, prepared):
        df, X, y, prep, _ = prepared
        trainer = MCALeadScoringTrainer(cfg, prep)
        trainer.train(X, y)
        trainer.save()
        pipeline = MCALeadScoringTrainer.load(cfg.model_artifact_path)
        scorer = MCALeadScorer(cfg, pipeline)
        out = scorer.save_output(scorer.score(df))
        assert out.exists()
        result = pd.read_csv(out)
        assert "fund_probability" in result.columns
        assert "score_tier" in result.columns
