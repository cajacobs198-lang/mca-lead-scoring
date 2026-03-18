"""
main.py — MCA Lead Scoring Engine pipeline orchestrator.

Modes:
  python main.py --full    # Generate-safe: train + score (default)
  python main.py --train   # Train only
  python main.py --score   # Score only (model must exist)
  python main.py --api     # Launch FastAPI server
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.loader import MCAIngestionPipeline
from src.features.engineer import MCAFeatureEngineer
from src.models.trainer import MCALeadScoringTrainer
from src.models.scorer import MCALeadScorer
from src.utils.config import PipelineConfig
from src.utils.logger import get_logger

logger = get_logger("main")


def run_training(cfg: PipelineConfig) -> dict:
    t0 = time.time()
    logger.info("━" * 60)
    logger.info("  MCA LEAD SCORING ENGINE — TRAINING PIPELINE")
    logger.info("━" * 60)

    df = MCAIngestionPipeline(cfg).run()

    fe = MCAFeatureEngineer(cfg)
    df = fe.derive(df)
    X, y = fe.get_X_y(df)
    preprocessor = fe.build_preprocessor(X)

    trainer = MCALeadScoringTrainer(cfg, preprocessor)
    metrics = trainer.train(X, y)
    trainer.save()

    imp = trainer.get_feature_importance(X)
    logger.info(f"\nTop 15 Feature Importances:\n{imp.head(15).to_string(index=False)}")
    logger.info(f"\n✓ Training complete in {time.time()-t0:.1f}s — AUC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}")
    return metrics


def run_scoring(cfg: PipelineConfig) -> Path:
    t0 = time.time()
    logger.info("━" * 60)
    logger.info("  MCA LEAD SCORING ENGINE — SCORING PIPELINE")
    logger.info("━" * 60)

    import pandas as pd
    proc = cfg.processed_data_path
    if not proc.exists():
        df = MCAIngestionPipeline(cfg).run()
    else:
        df = pd.read_csv(proc, parse_dates=cfg.ingestion["date_columns"])
        logger.info(f"Loaded {len(df):,} processed leads")

    fe = MCAFeatureEngineer(cfg)
    df = fe.derive(df)

    model_path = cfg.model_artifact_path
    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}. Run --train first.")

    pipeline = MCALeadScoringTrainer.load(model_path)
    scorer   = MCALeadScorer(cfg, pipeline)
    scored   = scorer.score(df)
    out      = scorer.save_output(scored)

    preview_cols = ["lead_id", "business_name", "industry", "monthly_gross_receivables",
                    "owner_fico", "mca_position", "fund_probability", "score_tier"]
    available = [c for c in preview_cols if c in scored.columns]
    logger.info(f"\nTop 10 Scored Leads:\n{scored[available].head(10).to_string(index=False)}")
    logger.info(f"\n✓ Scoring complete in {time.time()-t0:.1f}s — output: {out}")
    return out


def run_api(cfg: PipelineConfig):
    try:
        import uvicorn
    except ImportError:
        logger.error("Install uvicorn: pip install uvicorn")
        sys.exit(1)
    host, port = cfg.api.get("host", "0.0.0.0"), cfg.api.get("port", 8000)
    logger.info(f"API → http://{host}:{port}  |  Docs → http://{host}:{port}/docs")
    uvicorn.run("src.api.app:app", host=host, port=port, reload=False)


def main():
    parser = argparse.ArgumentParser(description="MCA Lead Scoring Engine")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--full",  action="store_true")
    parser.add_argument("--api",   action="store_true")
    args = parser.parse_args()

    if not any([args.train, args.score, args.api]):
        args.full = True

    cfg = PipelineConfig()

    if args.api:
        run_api(cfg); return

    if args.train or args.full:
        metrics = run_training(cfg)
        mp = cfg.output_path.parent / "metrics.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(metrics, indent=2))
        logger.info(f"Metrics → {mp}")

    if args.score or args.full:
        run_scoring(cfg)


if __name__ == "__main__":
    main()
