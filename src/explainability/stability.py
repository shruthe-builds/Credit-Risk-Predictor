"""Explanation stability: do the REASONS for a prediction survive tiny, realistic changes to the input?

Procedure for each customer:
  1. Compute SHAP per original feature for the real input.
  2. Make n_rep slightly perturbed copies of the input (numeric fields only: Gaussian noise of
     `scale` x the training standard deviation, clipped to the training range, rounded for integer fields).
     Think "small data-entry / rounding differences", not adversarial attacks.
  3. Recompute SHAP for each copy and compare with the original using two measures:
       * top-k Jaccard : overlap of the k most important features (1 = same set)
       * rank correlation (Spearman) of the full SHAP vectors, clipped to [0, 1]
  4. stability_score = mean over copies of 0.5 * jaccard + 0.5 * clipped Spearman.
Equal weights because we have no evidence for any other split; the Step-D ablation can test it.

Not claimed as novel: explanation stability is an existing idea. Here it is one candidate reliability
signal, and the project evaluates whether it adds information beyond predictive uncertainty.
Limitations: categorical fields are not perturbed; the noise scale is a modelling choice (the script
reports results at several scales so you can see the sensitivity); it measures the explained base model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


class InputPerturbator:
    """Learns ranges from TRAIN data, then makes small numeric perturbations of any dataframe."""

    def __init__(self, numeric_cols: list[str]):
        self.numeric_cols = list(numeric_cols)

    def fit(self, X_train: pd.DataFrame) -> "InputPerturbator":
        num = X_train[self.numeric_cols].astype(float)
        self.std_ = num.std(ddof=0).replace(0, 1.0)
        self.lo_, self.hi_ = num.min(), num.max()
        self.is_int_ = {c: bool(np.all(np.isclose(num[c], np.round(num[c])))) for c in self.numeric_cols}
        return self

    def perturb(self, X: pd.DataFrame, scale: float, rng: np.random.Generator) -> pd.DataFrame:
        Xp = X.copy()
        for c in self.numeric_cols:
            noisy = X[c].astype(float) + rng.normal(0.0, scale * self.std_[c], len(X))
            noisy = noisy.clip(self.lo_[c], self.hi_[c])
            if self.is_int_[c]:
                noisy = noisy.round()
            Xp[c] = noisy.astype(X[c].dtype) if self.is_int_[c] else noisy
        return Xp


def topk_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Row-wise Jaccard similarity between the top-k |value| index sets of a and b."""
    out = np.zeros(len(a))
    for i in range(len(a)):
        sa = set(np.argsort(-np.abs(a[i]))[:k])
        sb = set(np.argsort(-np.abs(b[i]))[:k])
        out[i] = len(sa & sb) / len(sa | sb)
    return out


def rank_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlation (average ranks for ties). Constant rows: 1 if identical else 0."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    denom = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (ra * rb).sum(axis=1) / denom
    flat = denom == 0
    rho[flat] = np.where(np.all(a[flat] == b[flat], axis=1), 1.0, 0.0)
    return rho


def explanation_stability(explainer, X: pd.DataFrame, perturbator: InputPerturbator, scale: float = 0.05,
                          n_rep: int = 20, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Per-customer stability. `explainer` needs .shap_by_feature(X). Returns one row per input row."""
    rng = np.random.default_rng(seed)
    base = explainer.shap_by_feature(X)
    jac = np.zeros((len(X), n_rep))
    rho = np.zeros((len(X), n_rep))
    for r in range(n_rep):
        pert = explainer.shap_by_feature(perturbator.perturb(X, scale, rng))
        jac[:, r] = topk_jaccard(base, pert, k)
        rho[:, r] = rank_correlation(base, pert)
    score = 0.5 * jac + 0.5 * np.clip(rho, 0.0, 1.0)
    return pd.DataFrame({"jaccard_topk": jac.mean(axis=1), "spearman": rho.mean(axis=1),
                         "stability_score": score.mean(axis=1)}, index=X.index)
