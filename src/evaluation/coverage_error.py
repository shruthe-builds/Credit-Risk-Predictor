"""Automation-coverage vs error utilities (selective prediction).

Terminology
-----------
coverage       : fraction of cases the system handles automatically.
selective risk : error rate among ONLY the automatically handled cases.

A referral strategy is a score that ranks cases from most to least reliable. Automating the
`k` most reliable cases gives coverage k/n and a selective risk. Sweeping k traces the
risk-coverage curve. A better score gives lower risk at the same coverage.
"""
from __future__ import annotations

import numpy as np


def risk_coverage_curve(error: np.ndarray, unreliability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Selective risk at every coverage level.

    Parameters
    ----------
    error         : 0/1 array, 1 = the automated decision would be wrong.
    unreliability : array, HIGHER = less reliable (refer these first).

    Returns (coverage, risk), both of length n. coverage[k-1] = k/n and risk[k-1] is the error
    rate among the k most reliable cases. The last point is (1.0, overall error rate).
    A stable sort is used so ties keep input order (deterministic results).
    """
    error = np.asarray(error, dtype=float)
    unreliability = np.asarray(unreliability, dtype=float)
    if error.shape != unreliability.shape or error.ndim != 1:
        raise ValueError("error and unreliability must be 1-D arrays of equal length.")
    if len(error) == 0:
        raise ValueError("Empty input.")
    order = np.argsort(unreliability, kind="mergesort")
    k = np.arange(1, len(error) + 1)
    risk = np.cumsum(error[order]) / k
    return k / len(error), risk


def aurc(error: np.ndarray, unreliability: np.ndarray) -> float:
    """Area under the risk-coverage curve (mean selective risk over all coverage levels). Lower is better.

    A random ranking gives roughly the overall error rate; a perfect ranking is much lower.
    """
    _, risk = risk_coverage_curve(error, unreliability)
    return float(risk.mean())


def risk_at_coverage(error: np.ndarray, unreliability: np.ndarray, coverage: float) -> float:
    """Selective risk when automating the most reliable `coverage` fraction of cases."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1].")
    cov, risk = risk_coverage_curve(error, unreliability)
    k = int(np.ceil(coverage * len(cov) - 1e-12))
    return float(risk[max(k, 1) - 1])