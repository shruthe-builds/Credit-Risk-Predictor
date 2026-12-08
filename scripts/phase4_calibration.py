"""PHASE 4: calibrate the stacked ensemble on VALIDATION data. The test set is not used.

Run from the project root:   python scripts/phase4_calibration.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.data.load_data import load_dataset
from src.data.preprocess import build_preprocessor, split_train_val_test
from src.evaluation.calibration_metrics import expected_calibration_error, plot_reliability_diagram
from src.models.baselines import build_models
from src.models.calibration import cross_fitted, make_calibrator
from src.models.ensemble import build_stacking
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("phase4")
METHODS = ["none", "platt", "isotonic"]


def main() -> None:
    cfg = load_config()
    X, y, num_cols, cat_cols = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], cfg.seed)
    X_tr, y_tr = parts["train"]
    X_val, y_val = parts["val"]

    pre = build_preprocessor(num_cols, cat_cols)
    stack = build_stacking(pre, build_models(cfg.seed), cfg.seed).fit(X_tr, y_tr)
    p_val = stack.predict_proba(X_val)[:, 1]

    rows, curves = [], {}
    for m in METHODS:
        p_cal = cross_fitted(p_val, y_val, m, cfg.seed)      # honest: calibrator never saw the row it scores
        rows.append({
            "method": m,
            "brier": brier_score_loss(y_val, p_cal),
            "log_loss": log_loss(y_val, p_cal.clip(1e-6, 1 - 1e-6)),
            "ece_10bins": expected_calibration_error(y_val, p_cal, 10),
            "ece_5bins": expected_calibration_error(y_val, p_cal, 5),
            "roc_auc": roc_auc_score(y_val, p_cal),
        })
        curves[m] = (y_val, p_cal)

    table = pd.DataFrame(rows).set_index("method").round(4)
    log.info("Calibration comparison on validation (cross-fitted, test not used):\n%s", table.to_string())

    best = table["brier"].idxmin()                           # selection rule: lowest cross-fitted Brier on validation
    log.info("Selected method: %s (lowest cross-fitted Brier). If 'none' wins, calibration did not help.", best)

    calibrator = make_calibrator(best).fit(p_val, y_val)      # final calibrator uses ALL validation rows
    joblib.dump({"method": best, "calibrator": calibrator}, cfg.path("models_dir") / "calibrator.joblib")
    joblib.dump(stack, cfg.path("models_dir") / "stacking.joblib")

    out_csv = cfg.path("results_dir") / "phase4_calibration_val.csv"
    table.to_csv(out_csv)
    fig = cfg.path("figures_dir") / "phase4_reliability_diagram.png"
    plot_reliability_diagram(curves, fig, n_bins=5, title="Stacked ensemble: reliability diagram (validation, 5 bins)")
    log.info("Saved %s, %s and calibrator.joblib", out_csv, fig)


if __name__ == "__main__":
    main()