"""Phase 5: does ensemble disagreement predict errors, and does it add to plain confidence? (RQ1)

Uses the VALIDATION split only. The test set is never loaded into any computation here.
Loads the models already fitted in Phases 2-3 (models/saved/*.joblib); nothing is re-fitted
except a tiny 2-feature logistic regression used for the "combined" signal, which is
evaluated out-of-fold.

Run from the project root:
    python scripts\\phase5_uncertainty.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no GUI needed; we only save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_dataset  # noqa: E402
from src.data.preprocess import split_train_val_test  # noqa: E402
from src.evaluation.coverage_error import aurc, risk_at_coverage, risk_coverage_curve  # noqa: E402
from src.reliability.uncertainty import (  # noqa: E402
    BASE_MODEL_ORDER,
    ensemble_disagreement,
    prediction_confidence,
    prediction_errors,
)
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

log = get_logger("phase5")

SIGNALS = {
    "confidence_only": "Confidence only (1 - confidence)",
    "disagreement_std": "Disagreement (std)",
    "disagreement_range": "Disagreement (range)",
    "confidence_plus_std": "Confidence + std (out-of-fold LR)",
}
COVERAGE_POINTS = (0.9, 0.8, 0.7, 0.6)


# --------------------------------------------------------------------------- loading
def _predict_proba_positive(path: Path, X: pd.DataFrame) -> np.ndarray:
    """Load a saved model and return P(high risk) for raw (un-preprocessed) validation rows."""
    if not path.exists():
        existing = sorted(p.name for p in path.parent.glob("*.joblib"))
        raise FileNotFoundError(f"{path.name} not found in {path.parent}. Files present: {existing}")
    model = joblib.load(path)
    try:
        return np.asarray(model.predict_proba(X))[:, 1]
    except Exception as exc:  # noqa: BLE001 - we want to show a helpful message, whatever the cause
        raise RuntimeError(
            f"Could not call predict_proba on raw validation data for {path.name}: {exc!r}. "
            "Phase 5 expects each saved model to include its preprocessing (a fitted Pipeline)."
        ) from exc


def load_validation_probabilities(models_dir: Path, X_val: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    base = pd.DataFrame({name: _predict_proba_positive(models_dir / f"{name}.joblib", X_val) for name in BASE_MODEL_ORDER})
    # Calibration selected "none" in Phase 4, so the stacked probability is used as-is.
    p_ens = _predict_proba_positive(models_dir / "stacking.joblib", X_val)
    return base, p_ens


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(stat_fn, n: int, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile bootstrap CI of stat_fn(indices). NaN results (degenerate resamples) are skipped."""
    vals = []
    for _ in range(n_boot):
        v = stat_fn(rng.integers(0, n, n))
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def out_of_fold_combined(features: np.ndarray, error: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold predicted error probability from a 2-feature logistic regression.

    Each case is scored by a model that never saw that case. Repeated 5-fold CV, averaged,
    reduces the noise that a single split would add on only ~200 rows.
    """
    n_splits = int(min(5, error.sum(), len(error) - error.sum()))
    if n_splits < 2:
        raise ValueError("Too few errors (or too few correct cases) for cross-validation.")
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=10, random_state=seed)
    sums, counts = np.zeros(len(error)), np.zeros(len(error))
    for tr, te in cv.split(features, error):
        scaler = StandardScaler().fit(features[tr])
        clf = LogisticRegression(max_iter=1000).fit(scaler.transform(features[tr]), error[tr])
        sums[te] += clf.predict_proba(scaler.transform(features[te]))[:, 1]
        counts[te] += 1
    return sums / counts


def tertile_table(error: np.ndarray, score: np.ndarray, label: str) -> pd.DataFrame:
    """Error rate in the low / middle / high thirds of a score (rank-based so ties cannot break it)."""
    ranks = pd.Series(score).rank(method="first")
    groups = pd.qcut(ranks, 3, labels=["low", "middle", "high"])
    out = pd.DataFrame({"error": error, "group": groups}).groupby("group", observed=True)["error"].agg(["count", "mean"])
    out.columns = ["n", "error_rate"]
    out.index.name = label
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threshold", type=float, default=0.5, help="decision threshold that defines an 'error' (default 0.5)")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for confidence intervals")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.seed
    X, y, _, _ = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], seed)
    X_val, y_val = parts["val"]  # the test split is deliberately ignored
    y_val = y_val.to_numpy()

    base, p_ens = load_validation_probabilities(cfg.path("models_dir"), X_val)
    dis = ensemble_disagreement(base)
    log.info("Sanity check vs Phase 3 log: mean std=%.3f, mean range=%.3f (Phase 3 printed 0.085 / 0.214)",
             dis["prob_std"].mean(), dis["prob_range"].mean())

    conf = prediction_confidence(p_ens, args.threshold)
    error = prediction_errors(p_ens, y_val, args.threshold)
    n, n_err = len(error), int(error.sum())
    log.info("Validation rows=%d | threshold=%.2f | errors=%d (error rate %.3f)", n, args.threshold, n_err, error.mean())
    if n_err < 20:
        log.warning("Only %d errors: every conclusion below is very uncertain.", n_err)

    # Unreliability scores: HIGHER = less reliable = refer first.
    low_conf = 1.0 - conf
    scores = {
        "confidence_only": low_conf,
        "disagreement_std": dis["prob_std"].to_numpy(),
        "disagreement_range": dis["prob_range"].to_numpy(),
    }
    scores["confidence_plus_std"] = out_of_fold_combined(np.column_stack([low_conf, scores["disagreement_std"]]), error, seed)

    rng = np.random.default_rng(seed)

    # 1) Is disagreement just confidence in disguise?
    rho = spearmanr(low_conf, scores["disagreement_std"]).statistic
    rho_range = spearmanr(low_conf, scores["disagreement_range"]).statistic
    log.info("Spearman(1-confidence, std)=%.3f  Spearman(1-confidence, range)=%.3f", rho, rho_range)

    # 2) Error rate by thirds of each raw signal
    for key in ("confidence_only", "disagreement_std"):
        log.info("Error rate by thirds of %s:\n%s", SIGNALS[key], tertile_table(error, scores[key], "third").round(3).to_string())

    # 3) Error-detection AUROC and risk-coverage for every signal
    rows = []
    for key, sc in scores.items():
        auc = safe_auroc(error, sc)
        lo, hi = bootstrap_ci(lambda idx, sc=sc: safe_auroc(error[idx], sc[idx]), n, args.n_boot, rng)
        row = {"signal": key, "error_auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi, "aurc": aurc(error, sc)}
        for c in COVERAGE_POINTS:
            row[f"risk@{int(c * 100)}%cov"] = risk_at_coverage(error, sc, c)
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("signal")
    log.info("Error-detection summary (AUROC 0.5 = no better than chance; lower AURC/risk = better):\n%s",
             summary.round(3).to_string())
    log.info("Reference: always automating everything has selective risk %.3f at 100%% coverage; a random ranking gives AURC ~ %.3f",
             error.mean(), error.mean())

    # 4) Paired bootstrap: does each signal beat confidence-only on AURC?
    base_sc = scores["confidence_only"]
    diff_rows = []
    for key in ("disagreement_std", "disagreement_range", "confidence_plus_std"):
        sc = scores[key]
        f = lambda idx, sc=sc: aurc(error[idx], base_sc[idx]) - aurc(error[idx], sc[idx])  # >0 means `sc` is better
        point = aurc(error, base_sc) - aurc(error, sc)
        lo, hi = bootstrap_ci(f, n, args.n_boot, rng)
        verdict = ("CI excludes 0 (signal better)" if lo > 0 else "CI excludes 0 (signal WORSE)" if hi < 0
                   else "CI includes 0: no clear difference")
        diff_rows.append({"signal": key, "aurc_improvement_vs_confidence": point, "ci_low": lo, "ci_high": hi, "verdict": verdict})
    diffs = pd.DataFrame(diff_rows).set_index("signal")
    log.info("AURC improvement over confidence-only (positive = better), 95%% bootstrap CI:\n%s", diffs.round(4).to_string())

    # Save tables + per-row signals (useful for later phases and for your report)
    results_dir, fig_dir = cfg.path("results_dir"), cfg.path("figures_dir")
    summary.join(diffs, how="left").to_csv(results_dir / "phase5_uncertainty_val.csv")
    per_row = pd.concat([base.add_prefix("p_"), dis], axis=1).assign(
        p_ensemble=p_ens, confidence=conf, y_true=y_val, error=error, threshold=args.threshold)
    per_row.to_csv(results_dir / "phase5_uncertainty_rows_val.csv", index=False)

    # Figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    # Both scores are "higher = less reliable", so the thirds already run least -> most uncertain.
    t_conf = tertile_table(error, scores["confidence_only"], "third")["error_rate"].to_numpy()
    t_dis = tertile_table(error, scores["disagreement_std"], "third")["error_rate"].to_numpy()
    x = np.arange(3)
    ax[0].bar(x - 0.2, t_conf, 0.4, label="Thirds of (1 - confidence)")
    ax[0].bar(x + 0.2, t_dis, 0.4, label="Thirds of disagreement (std)")
    ax[0].set_xticks(x, ["least\nuncertain", "middle", "most\nuncertain"])
    ax[0].set_ylabel("error rate"); ax[0].set_title("Error rate by uncertainty third (validation)"); ax[0].legend(fontsize=8)
    for key, label in SIGNALS.items():
        cov, risk = risk_coverage_curve(error, scores[key])
        keep = cov >= 0.10  # below ~10% coverage only a handful of cases remain: pure noise
        ax[1].plot(cov[keep], risk[keep], label=label)
    ax[1].axhline(error.mean(), color="grey", ls="--", label="No referral")
    ax[1].set_xlabel("automation coverage"); ax[1].set_ylabel("selective risk (error among automated)")
    ax[1].set_title("Risk-coverage curves (validation)"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "phase5_uncertainty.png", dpi=150)
    plt.close(fig)
    log.info("Saved phase5_uncertainty_val.csv, phase5_uncertainty_rows_val.csv and phase5_uncertainty.png")


if __name__ == "__main__":
    main()