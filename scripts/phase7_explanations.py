"""PHASE 7: SHAP explanations + explanation-stability score, on VALIDATION customers.

Reads (does not change) what your earlier phases saved:  models/saved/stacking.joblib  (Phase 3/4)
                                                         models/saved/calibrator.joblib (Phase 4, optional)
Writes new files only:   reports/results/phase7_*.csv / .json,  reports/figures/phase7_*.png
The TEST set is not used. Perturbation ranges are learned from TRAIN only.

Run from the project root:   python scripts/phase7_explanations.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
import pandas as pd
from scipy.stats import spearmanr

from src.data.load_data import load_dataset
from src.data.preprocess import split_train_val_test
from src.explainability.shap_explainer import (TreeShapExplainer, format_factors, global_importance,
                                               top_factors)
from src.explainability.stability import InputPerturbator, explanation_stability
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("phase7")

EXPLAIN_MODEL = "lightgbm"      # base model whose SHAP values we explain (fallback: xgboost)
K_FACTORS = 3                   # reasons shown per customer
K_STABILITY = 5                 # top-k size for the Jaccard overlap
N_REP = 20                      # perturbed copies per customer
MAIN_SCALE = 0.05               # noise = 5% of the training std; other scales are a sensitivity check
SCALES = (0.02, 0.05, 0.10)


def main() -> None:
    cfg = load_config()
    stack_path = cfg.path("models_dir") / "stacking.joblib"
    if not stack_path.exists():
        raise SystemExit("models/saved/stacking.joblib not found - run phase3/phase4 first.")
    stack = joblib.load(stack_path)

    X, y, num_cols, cat_cols = load_dataset(cfg["dataset"]["name"], cfg.path("raw_dir"), cfg["dataset"]["raw_file"])
    s = cfg["split"]
    parts = split_train_val_test(X, y, s["train_size"], s["val_size"], s["test_size"], cfg.seed)
    X_tr, _ = parts["train"]
    X_val, y_val = parts["val"]                 # parts["test"] is deliberately never touched

    name = EXPLAIN_MODEL if EXPLAIN_MODEL in stack.named_estimators_ else "xgboost"
    explainer = TreeShapExplainer(stack.named_estimators_[name], num_cols + cat_cols)
    log.info("Explaining base model '%s' (%d encoded columns -> %d original features)",
             name, len(explainer.feature_names_), len(explainer.group_names_))

    # ---- integrity check: SHAP must add up to the model output -----------------------------------
    add_err = explainer.additivity_error(X_val)
    log.info("SHAP additivity check (max |probability difference|): %.2e", add_err)
    if add_err > 1e-3:
        log.warning("Additivity error is larger than expected - do not trust these explanations.")

    # ---- per-customer explanations ---------------------------------------------------------------
    shap_g = explainer.shap_by_feature(X_val)
    p_stack = stack.predict_proba(X_val)[:, 1]
    try:                                                    # use the saved calibrator if it loads
        cal = joblib.load(cfg.path("models_dir") / "calibrator.joblib")["calibrator"]
        p_final = np.asarray(cal.predict(p_stack), dtype=float)
    except Exception as e:  # noqa: BLE001
        log.warning("Calibrator not applied (%s); using the raw stack probability.", e)
        p_final = p_stack
    p_base = explainer.predict_proba(X_val)

    rows = []
    for i in range(len(X_val)):
        f = top_factors(shap_g[i], explainer.group_names_, X_val.iloc[i], K_FACTORS)
        rows.append({"row_id": X_val.index[i], "y_true": int(y_val.iloc[i]), "p_final": p_final[i],
                     f"p_{name}": p_base[i], "top_factors": format_factors(f)})
    out = pd.DataFrame(rows).set_index("row_id")

    # ---- stability at several noise scales (main scale is the one saved per customer) -------------
    pert = InputPerturbator(num_cols).fit(X_tr)             # ranges from TRAIN only
    summary_by_scale = {}
    for sc in SCALES:
        st = explanation_stability(explainer, X_val, pert, scale=sc, n_rep=N_REP, k=K_STABILITY, seed=cfg.seed)
        summary_by_scale[str(sc)] = {"mean": round(float(st["stability_score"].mean()), 4),
                                     "std": round(float(st["stability_score"].std()), 4),
                                     "p10": round(float(st["stability_score"].quantile(0.10)), 4),
                                     "median": round(float(st["stability_score"].median()), 4)}
        if sc == MAIN_SCALE:
            main = st
    out = out.join(main)

    # ---- context diagnostics (exploratory, 200 rows) ---------------------------------------------
    err = np.abs(y_val.to_numpy() - p_final)
    margin = np.abs(p_final - 0.5)
    diag = {
        "explained_model": name,
        "additivity_max_error": add_err,
        "explained_model_agreement_spearman": float(spearmanr(p_base, p_final)[0]),
        "stability_vs_abs_error_spearman": float(spearmanr(out["stability_score"], err)[0]),
        "stability_vs_confidence_margin_spearman": float(spearmanr(out["stability_score"], margin)[0]),
        "main_scale": MAIN_SCALE, "n_rep": N_REP, "k_stability": K_STABILITY, "n_val": int(len(X_val)),
        "stability_by_scale": summary_by_scale,
    }

    res = cfg.path("results_dir")
    out.round(4).to_csv(res / "phase7_explanations_val.csv")
    imp = global_importance(shap_g, explainer.group_names_)
    imp.round(4).to_csv(res / "phase7_global_importance.csv", index=False)
    (res / "phase7_stability_summary.json").write_text(json.dumps(diag, indent=2, default=float))

    # ---- figures ---------------------------------------------------------------------------------
    fig_dir = cfg.path("figures_dir")
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1f5fbf")
    ax.set_xlabel("Mean |SHAP| (log-odds of high risk)"); ax.set_title(f"Global feature importance ({name}, validation)")
    fig.tight_layout(); fig.savefig(fig_dir / "phase7_global_importance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.hist(out["stability_score"], bins=20, color="#1f5fbf")
    ax.set_xlabel(f"Explanation stability (noise = {MAIN_SCALE:g} x std)"); ax.set_ylabel("Customers")
    ax.set_title("Explanation stability, validation"); fig.tight_layout()
    fig.savefig(fig_dir / "phase7_stability_hist.png", dpi=150); plt.close(fig)

    picks = [("highest predicted risk", int(np.argmax(p_final))), ("lowest predicted risk", int(np.argmin(p_final)))]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"wspace": 1.1})
    for ax, (label, i) in zip(axes, picks):
        order = np.argsort(-np.abs(shap_g[i]))[:8][::-1]
        vals = shap_g[i][order]
        ax.barh([(f"{explainer.group_names_[j]}={X_val.iloc[i][explainer.group_names_[j]]}")[:34] for j in order], vals,
                color=["#d1495b" if v > 0 else "#4c9f70" for v in vals])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{label}\nP(high risk) = {p_final[i]:.2f}", fontsize=9); ax.set_xlabel("SHAP (log-odds)")
        ax.tick_params(axis="y", labelsize=8)
    fig.savefig(fig_dir / "phase7_example_explanations.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    print(json.dumps(diag, indent=2, default=float))
    print("\nTop global features:\n", imp.head(8).round(3).to_string(index=False))
    print("\nExample explanations:\n", out[["p_final", "top_factors", "stability_score"]].head(5).round(3).to_string())
    log.info("Saved results to %s and figures to %s. Test set untouched.", res, fig_dir)


if __name__ == "__main__":
    main()
