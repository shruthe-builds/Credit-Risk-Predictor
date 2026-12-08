"""STEP D: build the Credit Risk Reliability Gate (CRRG) and evaluate it honestly.

Order of work (this order is what keeps the test set clean):
  1. DEVELOPMENT SET = train + validation (800 customers). Every customer gets signals from a model that did NOT
     train on them (5-fold out-of-fold). This gives 800 usable rows instead of the 200 in validation alone.
  2. On the development set ONLY: choose the decision threshold, run the ablation (confidence only -> + disagreement
     -> + data reliability -> + explanation stability), learn the combiner weights, set the referral threshold tau.
  3. Fit the final models on all development rows and SAVE the gate (models/saved/crrg_gate.joblib).
  4. Only now open the TEST set - once - and report: the ablation, the gate's operating point, and a stress test
     with deliberately corrupted inputs. Nothing above is adjusted after seeing these numbers.

Reads (does not change): models/saved/calibrator.joblib (to learn which calibration method Phase 4 chose).
Run from the project root:   python scripts/stepD_gate_experiments.py      (about 1-3 minutes)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.load_data import load_dataset
from src.data.preprocess import build_preprocessor, split_train_val_test
from src.evaluation.gate_eval import engine_table, plot_risk_coverage, reliability_for_variant, summarize_variants
from src.evaluation.signal_eval import error_vector
from src.explainability.shap_explainer import TreeShapExplainer
from src.explainability.stability import InputPerturbator, explanation_stability
from src.models.baselines import build_models
from src.models.calibration import cross_fitted, make_calibrator
from src.models.ensemble import base_probabilities, build_stacking
from src.reliability.data_reliability import DataReliabilityScorer, corrupt_rows
from src.reliability.gate import (FULL_VARIANT, VARIANT_COLUMNS, CRRGGate, ReliabilityCombiner, build_signal_frame,
                                  select_decision_threshold, select_tau)
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("stepD")

DECISION_THRESHOLD = None  # None = choose on the development set by balanced accuracy; or set a fixed value such as 0.5
TARGET_COVERAGE = 0.80     # operational choice: automate ~80% of valid records, refer ~20% (see gate.py docstring)
N_FOLDS = 5
EXPLAIN_MODEL = "lightgbm"
STAB_SCALE, STAB_REPS, STAB_K = 0.05, 20, 5      # same settings as the Phase 7 explanation step
N_BOOT = 1000
STRESS_KINDS = ("extreme_values", "implausible_combo", "missing", "unseen_category")


def fit_stack(X, y, num, cat, seed):
    return build_stacking(build_preprocessor(num, cat), build_models(seed), seed).fit(X, y)


def out_of_fold_signals(X_dev, y_dev, num, cat, seed) -> dict:
    """Signals for every development row, each produced by models trained WITHOUT that row."""
    n = len(X_dev)
    p_stack, stab = np.zeros(n), np.zeros(n)
    data_rel, data_flag = np.zeros(n), np.empty(n, dtype=object)
    P, names = None, None
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(X_dev, y_dev.to_numpy()), 1):
        t0 = time.time()
        X_tr, y_tr, X_te = X_dev.iloc[tr], y_dev.iloc[tr], X_dev.iloc[te]
        stack = fit_stack(X_tr, y_tr, num, cat, seed)
        names, Pk = base_probabilities(stack, X_te)
        if P is None:
            P = np.zeros((n, Pk.shape[1]))
        P[te] = Pk
        p_stack[te] = stack.predict_proba(X_te)[:, 1]
        ds = DataReliabilityScorer(num, cat, seed=seed).fit(X_tr).score(X_te)
        data_rel[te], data_flag[te] = ds["data_reliability"].to_numpy(), ds["data_flag"].to_numpy()
        name = EXPLAIN_MODEL if EXPLAIN_MODEL in stack.named_estimators_ else "xgboost"
        explainer = TreeShapExplainer(stack.named_estimators_[name], num + cat)
        pert = InputPerturbator(num).fit(X_tr)
        stab[te] = explanation_stability(explainer, X_te, pert, STAB_SCALE, STAB_REPS, STAB_K, seed)["stability_score"].to_numpy()
        log.info("out-of-fold %d/%d done (%.0fs)", k, N_FOLDS, time.time() - t0)
    return {"names": names, "P": P, "p_stack": p_stack, "stab": stab,
            "data": pd.DataFrame({"data_reliability": data_rel, "data_flag": data_flag.astype(str)}, index=X_dev.index)}


def operating_point(F: pd.DataFrame, y, errors, tau_conf: float) -> dict:
    """Numbers for the deployed gate at its chosen threshold, next to a confidence-only gate at the same budget."""
    y, errors = np.asarray(y), np.asarray(errors)
    act = F["action"].to_numpy()
    auto = np.char.startswith(act.astype(str), "AUTOMATE")
    approve, reject = act == "AUTOMATE_APPROVE", act == "AUTOMATE_REJECT"
    out_ = ~auto
    conf_auto = F["confidence"].to_numpy() >= tau_conf

    def mean_or_nan(v):
        return float(np.mean(v)) if len(v) else float("nan")

    return {
        "n": int(len(y)),
        "coverage_crrg": float(auto.mean()),
        "referral_rate": float((act == "REFER_FOR_REVIEW").mean()),
        "insufficient_evidence_rate": float((act == "INSUFFICIENT_EVIDENCE").mean()),
        "error_if_everything_automated": float(errors.mean()),
        "error_among_automated_crrg": mean_or_nan(errors[auto]),
        "error_among_not_automated_crrg": mean_or_nan(errors[out_]),
        "high_risk_rate_among_not_automated": mean_or_nan(y[out_]),
        "n_auto_approved": int(approve.sum()), "bad_rate_among_auto_approved": mean_or_nan(y[approve]),
        "n_auto_rejected": int(reject.sum()), "good_rate_among_auto_rejected": mean_or_nan(1 - y[reject]),
        "coverage_confidence_only": float(conf_auto.mean()),
        "error_among_automated_confidence_only": mean_or_nan(errors[conf_auto]),
    }


def stress_test(gate: CRRGGate, X_test, num, cat, tau_conf: float, seed: int) -> pd.DataFrame:
    """Share of records each gate would AUTOMATE when inputs are corrupted. Lower is safer for corrupted rows."""
    rows = []
    for kind in ("clean",) + STRESS_KINDS:
        Xk = X_test if kind == "clean" else corrupt_rows(X_test, kind, num, cat, seed)
        F = gate.assess(Xk, with_stability=True, with_factors=False)
        act = F["action"].to_numpy().astype(str)
        rows.append({"inputs": kind, "n": len(F),
                     "automated_by_confidence_only_gate": float((F["confidence"] >= tau_conf).mean()),
                     "automated_by_crrg": float(np.char.startswith(act, "AUTOMATE").mean()),
                     "referred_by_crrg": float((act == "REFER_FOR_REVIEW").mean()),
                     "insufficient_evidence_by_crrg": float((act == "INSUFFICIENT_EVIDENCE").mean())})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    seed = cfg.seed
    X, y, num, cat = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], seed)
    X_dev = pd.concat([parts["train"][0], parts["val"][0]])
    y_dev = pd.concat([parts["train"][1], parts["val"][1]])
    res, fig_dir, model_dir = cfg.path("results_dir"), cfg.path("figures_dir"), cfg.path("models_dir")
    try:
        method = str(joblib.load(model_dir / "calibrator.joblib")["method"])
    except Exception as e:  # noqa: BLE001
        log.warning("Could not read the Phase 4 calibration method (%s); using 'none'.", e)
        method = "none"
    log.info("Development set: %d customers (train+val); calibration method from Phase 4: %s", len(X_dev), method)

    # ---------------- 1. development signals (out-of-fold) ----------------------------------------------
    sig = out_of_fold_signals(X_dev, y_dev, num, cat, seed)
    p_dev = cross_fitted(sig["p_stack"], y_dev.to_numpy(), method, seed) if method != "none" else sig["p_stack"].copy()

    # ---------------- 2. choices made on the development set only ----------------------------------------
    if DECISION_THRESHOLD is None:
        t, ba = select_decision_threshold(y_dev, p_dev)
    else:
        t = float(DECISION_THRESHOLD)
        ba = float(select_decision_threshold(y_dev, p_dev, grid=[t])[1])
    ba_half = float(select_decision_threshold(y_dev, p_dev, grid=[0.5])[1])
    log.info("Decision threshold t=%.2f (balanced accuracy %.3f; at 0.5 it would be %.3f)", t, ba, ba_half)
    errors_dev = error_vector(y_dev.to_numpy(), p_dev, t)
    F_dev = build_signal_frame(p_dev, sig["P"], sig["data"], sig["stab"], t)

    probs = {n: sig["P"][:, j] for j, n in enumerate(sig["names"])}
    probs["stacking_ensemble"] = sig["p_stack"]
    if method != "none":
        probs["stacking_ensemble_calibrated"] = p_dev
    engines = engine_table(y_dev, probs).round(4)
    engines.to_csv(res / "stepD_dev_engines.csv", index=False)

    rel_dev = {v: reliability_for_variant(c, F_dev, errors_dev, seed=seed) for v, c in VARIANT_COLUMNS.items()}
    abl_dev = summarize_variants(rel_dev, errors_dev, N_BOOT, seed)
    abl_dev.round(4).to_csv(res / "stepD_dev_ablation.csv", index=False)

    valid = (F_dev["data_flag"] == "OK").to_numpy()
    tau = select_tau(rel_dev[FULL_VARIANT], valid, TARGET_COVERAGE)
    tau_conf = select_tau(F_dev["confidence"], valid, TARGET_COVERAGE)
    combiner = ReliabilityCombiner(VARIANT_COLUMNS[FULL_VARIANT]).fit(F_dev, errors_dev)
    weights = combiner.weights()
    log.info("Learned weights (negative = signal helps): %s", {k: round(v, 3) for k, v in weights.items()})

    # ---------------- 3. final models on all development rows; SAVE the gate before the test set is opened --
    log.info("Fitting final models on all %d development customers ...", len(X_dev))
    stack = fit_stack(X_dev, y_dev, num, cat, seed)
    gate = CRRGGate(stack, make_calibrator(method).fit(sig["p_stack"], y_dev.to_numpy()),
                    DataReliabilityScorer(num, cat, seed=seed).fit(X_dev), InputPerturbator(num).fit(X_dev), combiner,
                    t, tau, num, cat, EXPLAIN_MODEL, float(np.median(sig["stab"])), STAB_SCALE, STAB_REPS, STAB_K, seed)
    joblib.dump(gate, model_dir / "crrg_gate.joblib")
    log.info("Saved models/saved/crrg_gate.joblib. Opening the TEST set now (once).")

    # ---------------- 4. TEST SET: first touched here --------------------------------------------------------
    X_te, y_te = parts["test"]
    F_te = gate.assess(X_te, with_stability=True, with_factors=True)
    errors_te = error_vector(y_te.to_numpy(), F_te["p_final"].to_numpy(), t)
    rel_te = {v: reliability_for_variant(c, F_te, errors_te, F_fit=F_dev, errors_fit=errors_dev, seed=seed)
              for v, c in VARIANT_COLUMNS.items()}
    abl_te = summarize_variants(rel_te, errors_te, N_BOOT, seed)
    abl_te.round(4).to_csv(res / "stepD_test_ablation.csv", index=False)
    op = operating_point(F_te, y_te, errors_te, tau_conf)
    stress = stress_test(gate, X_te, num, cat, tau_conf, seed).round(4)
    stress.to_csv(res / "stepD_stress_test.csv", index=False)
    out = F_te[["p_final", "predicted_risk", "reliability", "action", "data_flag", "stability_score", "top_factors"]].copy()
    out.insert(0, "y_true", y_te.to_numpy())
    out.round(4).to_csv(res / "stepD_test_decisions.csv")

    # ---------------- figures -------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    plot_risk_coverage(axes[0], rel_dev, errors_dev, f"Development: {len(errors_dev)} out-of-fold customers")
    plot_risk_coverage(axes[1], rel_te, errors_te, f"Test: {len(errors_te)} customers (final, used once)")
    fig.tight_layout(); fig.savefig(fig_dir / "stepD_coverage_vs_error.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs = np.arange(len(stress)); w = 0.38
    ax.bar(xs - w / 2, stress["automated_by_confidence_only_gate"], w, color="#1f5fbf", label="confidence-only gate")
    ax.bar(xs + w / 2, stress["automated_by_crrg"], w, color="#d1495b", label="full CRRG")
    ax.set_xticks(xs); ax.set_xticklabels(stress["inputs"], fontsize=8)
    ax.set_ylabel("Share automated"); ax.set_title("Stress test: how much corrupted input is still automated?", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.savefig(fig_dir / "stepD_stress_test.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    summary = {"decision_threshold": t, "balanced_accuracy_dev": ba, "balanced_accuracy_at_0.5_dev": ba_half,
               "calibration_method": method, "target_coverage": TARGET_COVERAGE, "tau": tau, "tau_confidence_only": tau_conf,
               "learned_weights_standardised_negative_is_helpful": weights, "n_dev": int(len(X_dev)), "n_test": int(len(X_te)),
               "dev_error_if_everything_automated": float(errors_dev.mean()), "test_operating_point": op}
    (res / "stepD_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    show = ["variant", "error_auroc", "aurc", "risk@90%cov", "risk@80%cov", "risk@70%cov", "aurc_improvement_vs_confidence", "ci_low", "ci_high", "verdict"]
    print("\n== Prediction engines (out-of-fold, development) ==\n", engines.to_string(index=False))
    print("\n== Ablation, DEVELOPMENT (800 out-of-fold customers) ==\n", abl_dev[show].round(3).to_string(index=False))
    print("\n== Ablation, TEST (final) ==\n", abl_te[show].round(3).to_string(index=False))
    print("\n== Gate operating point on TEST ==\n", json.dumps(op, indent=2, default=float))
    print("\n== Stress test (share automated) ==\n", stress.to_string(index=False))
    print("\nLearned weights:", json.dumps({k: round(v, 3) for k, v in weights.items()}))
    log.info("Done. Results in %s, figures in %s", res, fig_dir)


if __name__ == "__main__":
    main()
