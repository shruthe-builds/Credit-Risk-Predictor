"""Baseline models and evaluation metrics (Phase 2).

Each model is a Pipeline: shared preprocessor -> classifier, so preprocessing is always
fitted on the training data only. y = 1 means HIGH RISK, and predict_proba[:, 1] is P(high risk).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from src.utils.logging import get_logger

log = get_logger(__name__)


def build_models(seed: int) -> dict:
    """Return unfitted classifiers. XGBoost / LightGBM are skipped if not installed."""
    models = {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=700 / 300, eval_metric="logloss", random_state=seed, n_jobs=1)
    except Exception as e:  # noqa: BLE001
        log.warning("XGBoost unavailable, skipping (%s)", e)
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)
    except Exception as e:  # noqa: BLE001
        log.warning("LightGBM unavailable, skipping (%s)", e)
    return models


def make_pipeline(preprocessor, classifier) -> Pipeline:
    return Pipeline([("pre", clone(preprocessor)), ("clf", classifier)])


def evaluate(y_true, proba, threshold: float = 0.5) -> dict:
    """Ranking (AUC), probability quality (Brier, log loss) and decision metrics at one threshold."""
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6)),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }