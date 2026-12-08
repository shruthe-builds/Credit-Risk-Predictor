"""Evaluation helpers for the reliability gate: ablation tables and coverage-vs-error curves.

Conventions (same as signal_eval.py): reliability = higher is safer; error = 1 when the automated decision
would be wrong. 'Selective risk' = error rate among the cases the system automates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.evaluation.signal_eval import (aurc, bootstrap_ci, error_auroc, oof_combine,
                                        paired_aurc_improvement, risk_at_coverage, risk_coverage)
from src.reliability.gate import BASELINE_VARIANT, VARIANT_COLUMNS, ReliabilityCombiner, select_decision_threshold

COLORS = {"C0_confidence_only": "#1f5fbf", "C_plus_disagreement": "#e69f00",
          "D_plus_data_reliability": "#009e73", "E_full_CRRG": "#d1495b"}
COVERAGES = (0.9, 0.8, 0.7, 0.6)


def reliability_for_variant(cols: list[str], F_eval: pd.DataFrame, errors_eval=None,
                            F_fit: pd.DataFrame | None = None, errors_fit=None, seed: int = 42) -> np.ndarray:
    """Reliability scores for one ablation variant.

    * confidence only : the confidence itself (no learning).
    * development     : F_fit is None -> out-of-fold scores (every row scored by a model that never saw it).
    * final evaluation: a combiner fitted on the development frame F_fit scores the new frame F_eval.
    """
    if list(cols) == ["confidence"]:
        return F_eval["confidence"].to_numpy(dtype=float)
    if F_fit is None:
        return oof_combine(F_eval[cols].to_numpy(dtype=float), errors_eval, seed)
    return ReliabilityCombiner(cols).fit(F_fit, errors_fit).score(F_eval)


def summarize_variants(rel_by_variant: dict[str, np.ndarray], errors, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Ablation table: AURC (lower is better), error AUROC, risk at fixed coverage, and a paired bootstrap test
    of every variant against the confidence-only baseline."""
    errors = np.asarray(errors)
    n = len(errors)
    rows = [{"variant": "no_referral (always automate)", "aurc": float(errors.mean()), "risk@100%cov": float(errors.mean())}]
    base = rel_by_variant[BASELINE_VARIANT]
    for name, rel in rel_by_variant.items():
        rel = np.asarray(rel, dtype=float)
        lo, hi = bootstrap_ci(lambda i, r=rel: error_auroc(r[i], errors[i]), n, n_boot, seed)
        row = {"variant": name, "n_signals": len(VARIANT_COLUMNS.get(name, [])), "error_auroc": error_auroc(rel, errors),
               "auroc_ci_low": lo, "auroc_ci_high": hi, "aurc": aurc(rel, errors), "risk@100%cov": float(errors.mean())}
        for c in COVERAGES:
            row[f"risk@{int(round(c * 100))}%cov"] = risk_at_coverage(rel, errors, c)
        if name != BASELINE_VARIANT:
            res = paired_aurc_improvement(base, rel, errors, n_boot, seed)
            row.update({"aurc_improvement_vs_confidence": res["aurc_improvement"], "ci_low": res["ci_low"],
                        "ci_high": res["ci_high"], "verdict": res["verdict"]})
        rows.append(row)
    return pd.DataFrame(rows)


def engine_table(y, probs_by_name: dict[str, np.ndarray]) -> pd.DataFrame:
    """Prediction engines compared on the same out-of-fold rows. Each uses its OWN balanced-accuracy threshold."""
    y = np.asarray(y)
    rows = []
    for name, p in probs_by_name.items():
        p = np.asarray(p, dtype=float)
        t, ba = select_decision_threshold(y, p)
        rows.append({"model": name, "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                     "brier": brier_score_loss(y, p), "threshold": t, "balanced_accuracy": ba,
                     "error_rate": float(((p >= t).astype(int) != y).mean())})
    return pd.DataFrame(rows)


def plot_risk_coverage(ax, rel_by_variant: dict[str, np.ndarray], errors, title: str) -> None:
    """Coverage (share automated) vs error among automated cases. Lower-left is better."""
    errors = np.asarray(errors)
    ax.axhline(errors.mean(), color="#6b7280", ls="--", lw=1, label=f"no referral / random ({errors.mean():.3f})")
    for name, rel in rel_by_variant.items():
        cov, risk = risk_coverage(np.asarray(rel, dtype=float), errors)
        keep = cov >= 0.3                                   # the first few cases make the curve very noisy
        ax.plot(cov[keep], risk[keep], color=COLORS.get(name, "k"), lw=1.8, label=name)
    ax.set_xlabel("Automation coverage"); ax.set_ylabel("Error among automated cases")
    ax.set_title(title, fontsize=10); ax.set_xlim(0.3, 1.0); ax.legend(fontsize=7, loc="upper left")
