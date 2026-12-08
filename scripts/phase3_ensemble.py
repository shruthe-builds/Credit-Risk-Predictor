"""PHASE 3: compare individual models vs soft-voting ensemble vs stacking ensemble.

Everything is fitted on TRAIN and scored on VALIDATION. The test set is not touched.
Run from the project root:   python scripts/phase3_ensemble.py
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
from src.models.ensemble import base_probabilities, build_soft_vote, build_stacking
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("phase3")


def main() -> None:
    cfg = load_config()
    X, y, num_cols, cat_cols = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], cfg.seed)
    X_tr, y_tr = parts["train"]
    X_val, y_val = parts["val"]

    pre = build_preprocessor(num_cols, cat_cols)
    models = build_models(cfg.seed)
    rows = []

    for name, clf in models.items():
        pipe = make_pipeline(pre, clf).fit(X_tr, y_tr)
        rows.append({"model": name, "type": "single", **evaluate(y_val, pipe.predict_proba(X_val)[:, 1])})

    vote = build_soft_vote(pre, models).fit(X_tr, y_tr)
    rows.append({"model": "soft_vote", "type": "ensemble", **evaluate(y_val, vote.predict_proba(X_val)[:, 1])})

    stack = build_stacking(pre, models, cfg.seed).fit(X_tr, y_tr)
    rows.append({"model": "stacking", "type": "ensemble", **evaluate(y_val, stack.predict_proba(X_val)[:, 1])})

    table = pd.DataFrame(rows).set_index("model").round(4)
    out = cfg.path("results_dir") / "phase3_ensemble_val.csv"
    table.to_csv(out)
    log.info("Validation results (test set not used):\n%s", table.sort_values("roc_auc", ascending=False).to_string())

    # What the stacker learned: how much it trusts each base model.
    coefs = stack.final_estimator_.coef_[0]
    log.info("Stacker weights: %s", {n: round(float(c), 3) for n, c in zip(stack.named_estimators_, coefs)})

    # Disagreement preview for Phase 5 (not a result, just a sanity check that the hook works).
    names, probs = base_probabilities(stack, X_val)
    log.info("Base-model probability spread on validation: mean std=%.3f, mean range=%.3f",
             probs.std(axis=1).mean(), (probs.max(axis=1) - probs.min(axis=1)).mean())

    joblib.dump(stack, cfg.path("models_dir") / "stacking.joblib")
    log.info("Saved %s and %s", out, cfg.path("models_dir") / "stacking.joblib")


if __name__ == "__main__":
    main()