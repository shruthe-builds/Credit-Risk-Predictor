"""Data reliability: is this customer record one the model has the right to score?

Two kinds of evidence, kept separate on purpose:

1. Input validity (hard checks, simple and explainable)
   - missing values (more than max_missing_frac of the record empty -> not enough evidence;
     imputation makes a half-empty record look "typical" to the OOD detectors, so missingness
     must be checked explicitly rather than left to them)
   - unseen category (a code never seen in training)
   - gross range violation (numeric value far outside the training range, e.g. age = 150)

2. Out-of-distribution (OOD) detection (soft, statistical), computed in the preprocessed space:
   - Isolation Forest   : catches records that are easy to isolate (unusual single values)
   - Mahalanobis (Ledoit-Wolf covariance) : catches unusual COMBINATIONS of features
   Each raw score is converted to a training percentile in [0, 1], so "0.97" reads as
   "more anomalous than 97% of the training records". Percentiles are comparable across detectors.

Everything is fitted on TRAINING data only (no leakage). The ood_quantile (default 0.99) is a
design choice, not tuned on any evaluation data: it means ~1% of training-like records are flagged.

Combined score (transparent, no learned weights):
    ood_pct          = mean(iforest_pct, mahalanobis_pct)
    data_reliability = (1 - ood_pct) * (1 - missing_fraction)
    data_reliability = 0     if unseen category, gross range violation, or missing_fraction > max_missing_frac
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest

from src.data.preprocess import build_preprocessor


class DataReliabilityScorer:
    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        range_margin: float = 0.25,
        max_missing_frac: float = 0.15,
        ood_quantile: float = 0.99,
        n_estimators: int = 300,
        seed: int = 42,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.range_margin = range_margin
        self.max_missing_frac = max_missing_frac
        self.ood_quantile = ood_quantile
        self.n_estimators = n_estimators
        self.seed = seed
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame) -> "DataReliabilityScorer":
        """Fit on TRAINING rows only."""
        self.pre_ = build_preprocessor(self.numeric_cols, self.categorical_cols)
        Z = self.pre_.fit_transform(X)

        lo = X[self.numeric_cols].min()
        hi = X[self.numeric_cols].max()
        width = (hi - lo).replace(0, 1.0)
        self.lower_ = lo - self.range_margin * width
        self.upper_ = hi + self.range_margin * width
        self.known_cats_ = {c: set(X[c].dropna().astype(str).unique()) for c in self.categorical_cols}

        self.iforest_ = IsolationForest(
            n_estimators=self.n_estimators, contamination="auto", random_state=self.seed
        ).fit(Z)
        self.cov_ = LedoitWolf().fit(Z)

        # Sorted training scores define the percentile scale.
        self.train_if_ = np.sort(-self.iforest_.score_samples(Z))
        self.train_md_ = np.sort(self.cov_.mahalanobis(Z))
        self._fitted = True
        return self

    # ---------------------------------------------------------------- score
    @staticmethod
    def _percentile(sorted_train: np.ndarray, values: np.ndarray) -> np.ndarray:
        return np.searchsorted(sorted_train, values, side="right") / len(sorted_train)

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("DataReliabilityScorer must be fitted before scoring.")
        n_cols = len(self.numeric_cols) + len(self.categorical_cols)

        nums = X[self.numeric_cols]
        n_missing = X[self.numeric_cols + self.categorical_cols].isna().sum(axis=1).to_numpy()
        n_range = ((nums < self.lower_) | (nums > self.upper_)).sum(axis=1).to_numpy()
        n_unseen = np.zeros(len(X), dtype=int)
        for c in self.categorical_cols:
            vals = X[c]
            unseen = vals.notna() & ~vals.astype(str).isin(self.known_cats_[c])
            n_unseen += unseen.to_numpy().astype(int)

        Z = self.pre_.transform(X)
        if_pct = self._percentile(self.train_if_, -self.iforest_.score_samples(Z))
        md_pct = self._percentile(self.train_md_, self.cov_.mahalanobis(Z))
        ood_pct = (if_pct + md_pct) / 2.0

        missing_frac = n_missing / n_cols
        hard_invalid = (n_unseen > 0) | (n_range > 0) | (missing_frac > self.max_missing_frac)
        reliability = (1.0 - ood_pct) * (1.0 - missing_frac)
        reliability = np.where(hard_invalid, 0.0, reliability)

        flag = np.where(hard_invalid, "INVALID", np.where(ood_pct > self.ood_quantile, "OOD", "OK"))
        return pd.DataFrame(
            {
                "n_missing": n_missing,
                "n_range_violations": n_range,
                "n_unseen_categories": n_unseen,
                "iforest_pct": if_pct,
                "mahalanobis_pct": md_pct,
                "ood_pct": ood_pct,
                "data_reliability": reliability,
                "data_flag": flag,
            },
            index=X.index,
        )


def corrupt_rows(
    X: pd.DataFrame,
    kind: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int = 0,
) -> pd.DataFrame:
    """Create synthetic bad inputs to test whether the detector can catch them.

    kinds:
      extreme_values     : two random numeric columns per row multiplied by 10
      implausible_combo  : each column shuffled independently (values stay in range,
                           but the combination of values is unrealistic)
      missing            : 30% of cells blanked
      unseen_category    : one categorical column per row set to a never-seen code
    """
    rng = np.random.default_rng(seed)
    Xc = X.copy().reset_index(drop=True)
    n = len(Xc)

    if kind == "extreme_values":
        for i in range(n):
            for c in rng.choice(numeric_cols, size=2, replace=False):
                Xc.loc[i, c] = Xc.loc[i, c] * 10
    elif kind == "implausible_combo":
        for c in numeric_cols + categorical_cols:
            Xc[c] = Xc[c].sample(frac=1.0, random_state=int(rng.integers(1_000_000))).to_numpy()
    elif kind == "missing":
        cols = numeric_cols + categorical_cols
        mask = rng.random((n, len(cols))) < 0.30
        for j, c in enumerate(cols):
            Xc[c] = Xc[c].astype(object).where(~mask[:, j], np.nan)
        Xc[numeric_cols] = Xc[numeric_cols].apply(pd.to_numeric)
    elif kind == "unseen_category":
        for i in range(n):
            c = rng.choice(categorical_cols)
            Xc.loc[i, c] = "ZZ_UNSEEN"
    else:
        raise ValueError(f"unknown corruption kind '{kind}'")
    return Xc