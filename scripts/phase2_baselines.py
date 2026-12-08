"""PHASE 2: train baseline models on TRAIN, evaluate on VALIDATION (test set stays untouched).

Run from the project root:   python scripts/phase2_baselines.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src.data.load_data import load_dataset
from src.data.preprocess import build_preprocessor, split_train_val_test
from src.models.baselines import build_models, evaluate, make_pipeline
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("phase2")


def main() -> None:
    cfg = load_config()
    X, y, num_cols, cat_cols = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], cfg.seed)
    X_tr, y_tr = parts["train"]
    X_val, y_val = parts["val"]

    pre = build_preprocessor(num_cols, cat_cols)
    rows = []
    for name, clf in build_models(cfg.seed).items():
        pipe = make_pipeline(pre, clf).fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_val)[:, 1]
        m = evaluate(y_val, proba)
        rows.append({"model": name, **m})
        log.info("%-14s AUC=%.3f PR-AUC=%.3f Brier=%.3f recall=%.3f", name, m["roc_auc"], m["pr_auc"], m["brier"], m["recall"])
        joblib.dump(pipe, cfg.path("models_dir") / f"{name}.joblib")

    table = pd.DataFrame(rows).set_index("model").round(4).sort_values("roc_auc", ascending=False)
    out = cfg.path("results_dir") / "phase2_baselines_val.csv"
    table.to_csv(out)
    log.info("Validation results (test set not used):\n%s", table.to_string())
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()