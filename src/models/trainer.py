"""
src/models/trainer.py
---------------------
Trains and evaluates the MCA lead scoring model.

Model: GradientBoostingClassifier in a full sklearn Pipeline,
       tuned via RandomizedSearchCV optimizing ROC-AUC.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)


class MCALeadScoringTrainer:
    """
    Orchestrates train → tune → evaluate → save for MCA lead scoring.

    Usage:
        trainer = MCALeadScoringTrainer(config, preprocessor)
        metrics = trainer.train(X, y)
        trainer.save()
    """

    def __init__(self, config: PipelineConfig, preprocessor):
        self.cfg = config
        self.preprocessor = preprocessor
        self.model_pipeline: Pipeline | None = None
        self.metrics: dict[str, Any] = {}

    def train(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        cfg = self.cfg.model
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            stratify=y,
        )
        logger.info(
            f"Train/test: {len(X_train):,} / {len(X_test):,}  "
            f"(fund rate train={y_train.mean():.2%}, test={y_test.mean():.2%})"
        )

        pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("classifier",   GradientBoostingClassifier(random_state=cfg["random_state"])),
        ])

        param_grid = {f"classifier__{k}": v for k, v in cfg["param_grid"].items()}
        cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["random_state"])

        logger.info(f"RandomizedSearchCV: {cfg['n_iter']} iter, {cfg['cv_folds']}-fold, scoring={cfg['scoring']}")
        search = RandomizedSearchCV(
            pipeline, param_grid,
            n_iter=cfg["n_iter"], scoring=cfg["scoring"],
            cv=cv, n_jobs=-1, verbose=1,
            random_state=cfg["random_state"],
        )
        search.fit(X_train, y_train)

        self.model_pipeline = search.best_estimator_
        logger.info(f"Best CV AUC: {search.best_score_:.4f}")
        logger.info(f"Best params: {search.best_params_}")

        self.metrics = self._evaluate(X_test, y_test)
        return self.metrics

    def get_feature_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.model_pipeline:
            raise RuntimeError("Call train() first.")
        clf  = self.model_pipeline.named_steps["classifier"]
        prep = self.model_pipeline.named_steps["preprocessor"]
        try:
            names = prep.get_feature_names_out()
        except Exception:
            names = [f"f{i}" for i in range(len(clf.feature_importances_))]
        return (
            pd.DataFrame({"feature": names, "importance": clf.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self) -> Path:
        path = self.cfg.model_artifact_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model_pipeline, f)
        logger.info(f"Model saved → {path}")
        return path

    @classmethod
    def load(cls, path: Path) -> Pipeline:
        with open(path, "rb") as f:
            p = pickle.load(f)
        logger.info(f"Model loaded ← {path}")
        return p

    def _evaluate(self, X_test, y_test) -> dict[str, Any]:
        y_proba = self.model_pipeline.predict_proba(X_test)[:, 1]
        threshold = 0.40
        y_pred = (y_proba >= threshold).astype(int)

        auc  = roc_auc_score(y_test, y_proba)
        f1   = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        cm   = confusion_matrix(y_test, y_pred).tolist()

        metrics = dict(
            roc_auc=round(float(auc), 4), f1=round(float(f1), 4),
            precision=round(float(prec), 4), recall=round(float(rec), 4),
            confusion_matrix=cm, threshold=threshold, test_samples=len(y_test),
        )

        logger.info("─" * 55)
        logger.info(f"  ROC-AUC  : {auc:.4f}")
        logger.info(f"  F1 Score : {f1:.4f}")
        logger.info(f"  Precision: {prec:.4f}")
        logger.info(f"  Recall   : {rec:.4f}")
        logger.info(f"  Confusion Matrix:\n{np.array(cm)}")
        logger.info("─" * 55)
        logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Not Funded','Funded'])}")
        return metrics
