"""Calibration metrics and reliability-diagram plotting."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def reliability_table(y_true, proba, n_bins: int = 10) -> list[dict]:
    """Per-bin mean predicted probability vs observed high-risk rate (equal-width bins)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(proba, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "n": int(m.sum()), "mean_pred": float(proba[m].mean()),
                         "observed": float(y_true[m].mean())})
    return rows


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """ECE = sum over bins of (bin share) * |observed rate - mean predicted probability|.

    Caveat: with ~200 rows, many bins hold few cases, so ECE is noisy. Report it with the Brier score
    and the diagram, not on its own.
    """
    rows = reliability_table(y_true, proba, n_bins)
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] / total * abs(r["observed"] - r["mean_pred"]) for r in rows))


def plot_reliability_diagram(curves: dict, path: Path, n_bins: int = 10, title: str = "Reliability diagram") -> None:
    """curves: {label: (y_true, proba)}. Saves a PNG. Points on the dashed diagonal = perfectly calibrated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label, (y, p) in curves.items():
        rows = reliability_table(y, p, n_bins)
        ax.plot([r["mean_pred"] for r in rows], [r["observed"] for r in rows], marker="o", label=label)
    ax.set_xlabel("Mean predicted probability of high risk")
    ax.set_ylabel("Observed fraction of high risk")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)