"""Helpers to test whether a reliability signal predicts prediction errors.

Convention: a RELIABILITY score is higher = more trustworthy. An "error" is 1 when the
automated decision would have been wrong. Self-contained (does not depend on Phase 5 files).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def confidence(p: np.ndarray) -> np.ndarray:
    """|2p - 1|: 0 on the 0.5 boundary, 1 when fully certain."""
    return np.abs(2.0 * np.asarray(p) - 1.0)


def error_vector(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return ((np.asarray(p) >= threshold).astype(int) != np.asarray(y)).astype(int)


def risk_coverage(reliability: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Automate the most reliable cases first. Returns (coverage, selective risk) per k."""
    order = np.argsort(-np.asarray(reliability), kind="stable")
    e = np.asarray(errors)[order]
    k = np.arange(1, len(e) + 1)
    return k / len(e), np.cumsum(e) / k


def aurc(reliability: np.ndarray, errors: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better; random ranking ~ overall error rate)."""
    return float(risk_coverage(reliability, errors)[1].mean())


def risk_at_coverage(reliability: np.ndarray, errors: np.ndarray, cov: float) -> float:
    c, r = risk_coverage(reliability, errors)
    idx = max(int(np.ceil(cov * len(c))) - 1, 0)
    return float(r[idx])


def error_auroc(reliability: np.ndarray, errors: np.ndarray) -> float:
    """AUROC for detecting errors with (1 - reliability). 0.5 = chance."""
    if len(np.unique(errors)) < 2:
        return float("nan")
    return float(roc_auc_score(errors, -np.asarray(reliability)))


def error_by_thirds(reliability: np.ndarray, errors: np.ndarray) -> pd.DataFrame:
    """Error rate in the least / middle / most reliable third."""
    s = pd.Series(np.asarray(reliability))
    ranks = s.rank(method="first")
    bins = pd.qcut(ranks, 3, labels=["low_reliability", "middle", "high_reliability"])
    df = pd.DataFrame({"third": bins, "error": np.asarray(errors)})
    out = df.groupby("third", observed=True)["error"].agg(n="size", error_rate="mean")
    return out


def oof_combine(features: np.ndarray, errors: np.ndarray, seed: int = 42, n_splits: int = 5) -> np.ndarray:
    """Combine several signals with logistic regression, scored OUT-OF-FOLD.

    Returns a reliability score (higher = safer) for every row, each produced by a model that
    never saw that row. Avoids the optimistic bias of scoring rows used for fitting.
    """
    features = np.asarray(features, dtype=float)
    errors = np.asarray(errors)
    oof = np.zeros(len(errors))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(features, errors):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(features[tr], errors[tr])
        oof[te] = m.predict_proba(features[te])[:, 1]
    return 1.0 - oof


def bootstrap_ci(stat_fn, n: int, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for stat_fn(idx), idx = resampled row indices."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = stat_fn(idx)
        if not np.isnan(v):
            vals.append(v)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_aurc_improvement(
    baseline_rel: np.ndarray, new_rel: np.ndarray, errors: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict:
    """AURC(baseline) - AURC(new), positive = new signal is better. Paired bootstrap over rows."""
    baseline_rel, new_rel, errors = map(np.asarray, (baseline_rel, new_rel, errors))
    point = aurc(baseline_rel, errors) - aurc(new_rel, errors)
    lo, hi = bootstrap_ci(
        lambda i: aurc(baseline_rel[i], errors[i]) - aurc(new_rel[i], errors[i]), len(errors), n_boot, seed
    )
    if lo > 0:
        verdict = "CI excludes 0 (signal BETTER)"
    elif hi < 0:
        verdict = "CI excludes 0 (signal WORSE)"
    else:
        verdict = "CI includes 0 (no clear difference)"
    return {"aurc_improvement": point, "ci_low": lo, "ci_high": hi, "verdict": verdict}