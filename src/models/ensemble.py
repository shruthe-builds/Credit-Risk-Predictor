"""Ensemble models (Phase 3).

Two ensembles are built from the SAME base models so the comparison is fair:
  * soft_vote : plain average of the base models' probabilities (no learning, nothing to leak).
  * stacking  : a small Logistic Regression learns how to combine base-model probabilities.
                sklearn's StackingClassifier trains that combiner on OUT-OF-FOLD predictions
                (cv=5 inside the training set), so the combiner never sees predictions a base
                model made on its own training rows. This is what keeps stacking leak-safe.

The final combiner is deliberately NOT class-weighted: class weights push probabilities upward,
and we want probabilities that stay meaningful for the calibration/reliability phases.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.models.baselines import make_pipeline


def _estimators(preprocessor, models: dict) -> list[tuple]:
    return [(name, make_pipeline(preprocessor, clf)) for name, clf in models.items()]


def build_soft_vote(preprocessor, models: dict) -> VotingClassifier:
    return VotingClassifier(_estimators(preprocessor, models), voting="soft", n_jobs=1)


def build_stacking(preprocessor, models: dict, seed: int, n_splits: int = 5) -> StackingClassifier:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StackingClassifier(
        estimators=_estimators(preprocessor, models),
        final_estimator=LogisticRegression(max_iter=2000, random_state=seed),
        stack_method="predict_proba",
        cv=cv,
        n_jobs=1,
    )


def base_probabilities(fitted_ensemble, X) -> tuple[list[str], np.ndarray]:
    """P(high risk) from each fitted base model, shape (n_samples, n_models).

    Needed in Phase 5: the spread between these columns is the ensemble disagreement signal.
    """
    names = [n for n, _ in fitted_ensemble.estimators]
    est = fitted_ensemble.estimators_
    probs = np.column_stack([e.predict_proba(X)[:, 1] for e in est])
    return names, probs