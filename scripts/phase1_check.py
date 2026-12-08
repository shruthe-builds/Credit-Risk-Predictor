"""PHASE 1 check: load -> validate -> split -> fit preprocessor on train only -> save summary.

Run from the project root:   python scripts/phase1_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_data import load_dataset
from src.data.preprocess import build_preprocessor, split_train_val_test
from src.data.validation import validate_dataset
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("phase1")


def main() -> None:
    cfg = load_config()
    X, y, num_cols, cat_cols = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])

    report = validate_dataset(X, y, num_cols, cat_cols)
    log.info("Validation ok=%s problems=%s", report["ok"], report["problems"])
    log.info("Target counts (1 = high risk): %s", report["target_counts"])

    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], cfg.seed)
    sizes = {k: len(v[0]) for k, v in parts.items()}
    rates = {k: round(float(v[1].mean()), 3) for k, v in parts.items()}
    log.info("Split sizes %s | high-risk rate per split %s", sizes, rates)

    pre = build_preprocessor(num_cols, cat_cols)
    Xt = pre.fit_transform(parts["train"][0])          # fit on TRAIN only
    Xv = pre.transform(parts["val"][0])
    Xe = pre.transform(parts["test"][0])
    log.info("Transformed shapes train=%s val=%s test=%s", Xt.shape, Xv.shape, Xe.shape)

    out = cfg.path("results_dir") / "phase1_summary.json"
    summary = {"validation": report, "split_sizes": sizes, "high_risk_rate": rates,
               "n_features_after_encoding": int(Xt.shape[1])}
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
