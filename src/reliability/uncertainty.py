"""Predictive-uncertainty signals for the Credit Risk Reliability Gate (CRRG).

Two kinds of signal are computed here, and keeping them separate is the point of Phase 5:

  * CONFIDENCE  : how far the final ensemble probability is from the decision threshold.
                  A normal classifier already "has" this signal.
  * DISAGREEMENT: how much the individual base models differ from each other for the same
                  customer. A single probability cannot show this.

RQ1 asks whether disagreement tells us anything that confidence alone does not.

Conventions
-----------
* Probabilities are P(high risk), i.e. P(y = 1).
* The base-model matrix P has shape (n_samples, n_models); each column is one model.
* Every score returned here is oriented so that HIGHER = LESS RELIABLE only where the name
  says so (`prob_std`, `prob_range`). `prediction_confidence` is higher = more confident.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_MODEL_ORDER = ["logreg", "random_forest", "xgboost", "lightgbm"]


def validate_probability_matrix(P: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Return P as a float array after checking it is a sane (n_samples, n_models) matrix."""
    arr = np.asarray(P, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D (n_samples, n_models) array, got shape {arr.shape}")
    if arr.shape[1] < 2:
        raise ValueError("Disagreement needs at least 2 models (columns).")
    if not np.isfinite(arr).all():
        raise ValueError("Probability matrix contains NaN or infinite values.")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("Probabilities must lie in [0, 1].")
    return arr


def ensemble_disagreement(P: np.ndarray | pd.DataFrame) -> pd.DataFrame:
    """Per-customer disagreement between base models.

    prob_std   : population standard deviation (ddof=0) of the model probabilities.
    prob_range : max - min of the model probabilities.

    Why these two: they are simple, transparent and easy to explain in a viva. The range is
    sensitive to a single outlier model; the standard deviation reflects all models. Entropy
    and variance were considered and left out: variance is a monotone function of the std
    (same ranking, so no new information) and the binary entropy of the ensemble probability
    is a monotone function of confidence.
    """
    arr = validate_probability_matrix(P)
    return pd.DataFrame(
        {"prob_std": arr.std(axis=1, ddof=0), "prob_range": arr.max(axis=1) - arr.min(axis=1)}
    )


def prediction_confidence(p: np.ndarray | pd.Series, threshold: float = 0.5) -> np.ndarray:
    """Margin-based confidence in [0, 1]: 0 = exactly on the decision threshold, 1 = extreme.

    The distance to the threshold is rescaled by the room available on that side, so the
    measure is symmetric for any threshold. At threshold 0.5 it equals |2p - 1|.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1.")
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("Probabilities must be finite and lie in [0, 1].")
    return np.where(p >= threshold, (p - threshold) / (1.0 - threshold), (threshold - p) / threshold)


def prediction_errors(p: np.ndarray | pd.Series, y: np.ndarray | pd.Series, threshold: float = 0.5) -> np.ndarray:
    """1 where the thresholded prediction disagrees with the true label, else 0."""
    pred = (np.asarray(p, dtype=float) >= threshold).astype(int)
    return (pred != np.asarray(y).astype(int)).astype(int)