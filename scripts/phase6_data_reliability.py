"""PHASE 6: data reliability / out-of-distribution (OOD) detection.

Run from the project root:   python scripts/phase6_data_reliability.py

Two questions, answered separately:
  A. Does the detector work?        -> inject synthetic bad inputs into validation rows and
                                       check whether they are flagged (detector sanity check).
  B. Does it help referral (RQ1/2)? -> on the real validation rows, does data reliability predict
                                       the stacked model's errors, beyond plain confidence?

The detector is fitted on TRAIN only. Test data is not touched.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.data.load_data import load_dataset
from src.data.preprocess import split_train_val_test
from src.evaluation.signal_eval import (
    aurc, bootstrap_ci, confidence, error_auroc, error_by_thirds, error_vector, oof_combine,
    paired_aurc_improvement, risk_at_coverage, risk_coverage,
)
from src.reliability.data_reliability import DataReliabilityScorer, corrupt_rows
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("phase6")
CORRUPTIONS = ["extreme_values", "implausible_combo", "missing", "unseen_category"]


def load_stack(models_dir: Path):
    path = models_dir / "stacking.joblib"
    if not path.exists():
        found = sorted(p.name for p in models_dir.glob("*"))
        raise FileNotFoundError(f"{path} not found. Files in {models_dir}: {found}")
    return joblib.load(path)


def detector_sanity_check(scorer, X_val, num_cols, cat_cols, seed) -> pd.DataFrame:
    """Clean validation rows vs corrupted copies. AUROC 0.5 = detector cannot tell them apart."""
    clean = scorer.score(X_val)
    rows = []
    for kind in CORRUPTIONS:
        bad = scorer.score(corrupt_rows(X_val, kind, num_cols, cat_cols, seed=seed))
        labels = np.r_[np.zeros(len(clean)), np.ones(len(bad))]
        row = {"corruption": kind}
        for name, col, sign in [
            ("iforest_only", "iforest_pct", 1), ("mahalanobis_only", "mahalanobis_pct", 1),
            ("ood_pct", "ood_pct", 1), ("data_reliability", "data_reliability", -1),
        ]:
            s = sign * np.r_[clean[col].to_numpy(), bad[col].to_numpy()]
            row[name] = roc_auc_score(labels, s)
        row["flagged_share"] = float((bad["data_flag"] != "OK").mean())
        rows.append(row)
    out = pd.DataFrame(rows).set_index("corruption")
    out.loc["(clean rows flagged)", "flagged_share"] = float((clean["data_flag"] != "OK").mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.5, help="decision threshold used to define errors")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config()
    X, y, num_cols, cat_cols = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], cfg.seed)
    X_tr, _ = parts["train"]
    X_val, y_val = parts["val"]

    # ---- fit the detector on TRAIN only and save it for later phases
    scorer = DataReliabilityScorer(num_cols, cat_cols, seed=cfg.seed).fit(X_tr)
    models_dir, results_dir, fig_dir = cfg.path("models_dir"), cfg.path("results_dir"), cfg.path("figures_dir")
    joblib.dump(scorer, models_dir / "data_reliability.joblib")
    log.info("Fitted DataReliabilityScorer on %d training rows; saved data_reliability.joblib", len(X_tr))

    # ---- A. does the detector work?
    sanity = detector_sanity_check(scorer, X_val, num_cols, cat_cols, cfg.seed)
    log.info("A. Detector sanity check (AUROC clean-vs-corrupted; 0.5 = cannot tell apart):\n%s", sanity.round(3).to_string())
    sanity.to_csv(results_dir / "phase6_detector_sanity.csv")

    # ---- B. does it predict real errors?
    stack = load_stack(models_dir)
    p = stack.predict_proba(X_val)[:, 1]
    y_arr = y_val.to_numpy()
    err = error_vector(y_arr, p, args.threshold)
    sc = scorer.score(X_val)
    log.info("Validation rows=%d | threshold=%.2f | errors=%d (error rate %.3f)", len(err), args.threshold, err.sum(), err.mean())
    log.info("Flag counts on real validation rows: %s", sc["data_flag"].value_counts().to_dict())
    log.info("Missing cells in real validation rows: %d", int(sc["n_missing"].sum()))

    conf = confidence(p)
    rho = spearmanr(conf, sc["data_reliability"]).statistic
    log.info("Spearman(confidence, data_reliability)=%.3f", rho)

    signals = {
        "confidence_only": conf,
        "data_reliability": sc["data_reliability"].to_numpy(),
        "iforest_only": 1 - sc["iforest_pct"].to_numpy(),
        "mahalanobis_only": 1 - sc["mahalanobis_pct"].to_numpy(),
        "confidence_plus_data": oof_combine(np.c_[conf, sc["data_reliability"]], err, cfg.seed),
    }
    rows = []
    n = len(err)
    for name, rel in signals.items():
        lo, hi = bootstrap_ci(lambda i, r=rel: error_auroc(r[i], err[i]), n, args.n_boot, cfg.seed)
        rows.append({
            "signal": name, "error_auroc": error_auroc(rel, err), "auroc_ci_low": lo, "auroc_ci_high": hi,
            "aurc": aurc(rel, err), **{f"risk@{int(c*100)}%cov": risk_at_coverage(rel, err, c) for c in (0.9, 0.8, 0.7, 0.6)},
        })
    summary = pd.DataFrame(rows).set_index("signal")
    log.info("B. Error-detection summary (AUROC 0.5 = chance; lower AURC = better):\n%s", summary.round(3).to_string())
    log.info("Reference: always automating everything has risk %.3f", err.mean())
    summary.to_csv(results_dir / "phase6_error_detection_val.csv")

    log.info("Error rate by thirds of data_reliability:\n%s", error_by_thirds(signals["data_reliability"], err).round(3).to_string())

    comp = {}
    for name in ["data_reliability", "confidence_plus_data"]:
        comp[name] = paired_aurc_improvement(signals["confidence_only"], signals[name], err, args.n_boot, cfg.seed)
    comp_df = pd.DataFrame(comp).T
    log.info("AURC improvement over confidence-only (positive = better), 95%% bootstrap CI:\n%s", comp_df.to_string())
    comp_df.to_csv(results_dir / "phase6_vs_confidence_val.csv")

    out_rows = pd.concat([sc.reset_index(drop=True), pd.DataFrame({"p_stack": p, "y": y_arr, "error": err, "confidence": conf})], axis=1)
    out_rows.to_csv(results_dir / "phase6_data_reliability_rows_val.csv", index=False)

    # ---- figure
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    sanity.drop(index="(clean rows flagged)")[["iforest_only", "mahalanobis_only", "ood_pct", "data_reliability"]].plot.bar(ax=ax[0])
    ax[0].axhline(0.5, color="grey", ls="--", lw=1)
    ax[0].set_ylabel("AUROC"); ax[0].set_title("A. Detecting injected bad inputs"); ax[0].tick_params(axis="x", rotation=20)
    th = error_by_thirds(signals["data_reliability"], err)
    ax[1].bar(range(3), th["error_rate"], tick_label=["low", "middle", "high"])
    ax[1].axhline(err.mean(), color="grey", ls="--", lw=1, label="overall error")
    ax[1].set_xlabel("data reliability third"); ax[1].set_ylabel("error rate"); ax[1].set_title("B. Error rate by data reliability"); ax[1].legend()
    for name in ["confidence_only", "data_reliability", "confidence_plus_data"]:
        c, r = risk_coverage(signals[name], err)
        ax[2].plot(c, r, label=name)
    ax[2].set_xlabel("coverage"); ax[2].set_ylabel("selective risk"); ax[2].set_title("Risk-coverage"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "phase6_data_reliability.png", dpi=200)
    log.info("Saved phase6 CSVs and phase6_data_reliability.png")


if __name__ == "__main__":
    main()