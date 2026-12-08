"""Probability calibration (Phase 4).

Why: a model saying "0.80" should be right about 80% of the time. Ranking quality (AUC) says nothing
about that; calibration does.

Methods compared (both are fitted on VALIDATION probabilities, never on train or test):
  * platt    : logistic regression on the logit of the probability (2 parameters; stable on small data)
  * isotonic : monotone step function (flexible, but can overfit with only ~200 points)
  * none     : identity, kept as a candidate so we never "calibrate" if it does not help.

Honest comparison: because the calibrator is fitted on validation, scoring it on the same rows
would flatter it. `cross_fitted` therefore fits on k-1 folds of validation and predicts the held-out
fold, so every reported calibrated probability comes from a calibrator that never saw that row.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class IdentityCalibrator:
    name = "none"

    def fit(self, p, y):
        return self

    def predict(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float)


class PlattCalibrator:
    name = "platt"

    def __init__(self) -> None:
        self.model = LogisticRegression(C=1e6, max_iter=1000)  # large C ~ unregularised

    def fit(self, p, y):
        self.model.fit(_logit(p), np.asarray(y))
        return self

    def predict(self, p) -> np.ndarray:
        return self.model.predict_proba(_logit(p))[:, 1]


class IsotonicCalibrator:
    name = "isotonic"

    def __init__(self) -> None:
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, p, y):
        self.model.fit(np.asarray(p, dtype=float), np.asarray(y))
        return self

    def predict(self, p) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(p, dtype=float)), dtype=float)


def make_calibrator(method: str):
    table = {"none": IdentityCalibrator, "platt": PlattCalibrator, "isotonic": IsotonicCalibrator}
    if method not in table:
        raise ValueError(f"Unknown calibration method '{method}'. Choose from {list(table)}")
    return table[method]()


def cross_fitted(p, y, method: str, seed: int, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold calibrated probabilities (each row is calibrated by a calibrator that never saw it)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    out = np.zeros_like(p)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, held_idx in skf.split(p, y):
        cal = make_calibrator(method).fit(p[fit_idx], y[fit_idx])
        out[held_idx] = cal.predict(p[held_idx])
    return out