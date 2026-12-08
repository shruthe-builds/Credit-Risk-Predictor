"""SHAP explanations for ONE tree base model (default: LightGBM) inside the saved stack.

What SHAP gives you (viva-friendly):
  For one customer, SHAP splits the model's output (log-odds of high risk) into a base value plus one
  contribution per feature. Positive = pushes risk UP, negative = pushes risk DOWN. The pieces add up
  exactly to the model's output, and we CHECK that (additivity_error) instead of assuming it.

What SHAP does NOT give you: causality. It describes how THIS MODEL uses the inputs, not why a customer
defaults in the real world.

Design decisions:
  * Why one base model and not the whole stack? TreeExplainer is exact and fast for tree models; explaining
    the full stack would need slow model-agnostic KernelSHAP. Limitation to state in the report: the
    explanation is for the LightGBM base model; `explained_model_agreement` in the results shows how
    closely its ranking follows the final ensemble.
  * One-hot columns (e.g. status_A11, status_A12 ...) are summed back to the ORIGINAL feature (status),
    so a loan officer sees "checking account status", not 4 dummy columns. Sums stay exact because SHAP
    values are additive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def map_features_to_original(feature_names_out: list[str], original_cols: list[str]) -> list[str]:
    """Map each preprocessed column name back to the original input column it came from.

    Works with scikit-learn names such as 'num__duration' or 'cat__status_A11': strip the transformer
    prefix, then pick the LONGEST original column that equals the name or is followed by '_'.
    (Longest match matters: 'installment_rate' must not claim 'other_installment_plans_A143'.)
    """
    out = []
    for name in feature_names_out:
        core = name.rsplit("__", 1)[-1]
        best = None
        for col in original_cols:
            if core == col or core.startswith(col + "_"):
                if best is None or len(col) > len(best):
                    best = col
        out.append(best if best is not None else core)
    return out


class TreeShapExplainer:
    """Wraps a FITTED sklearn Pipeline whose last step is a tree classifier (LightGBM / XGBoost)."""

    def __init__(self, fitted_pipeline, original_cols: list[str]):
        import shap  # imported here so the rest of the project works without shap installed

        self.pre = fitted_pipeline[:-1]
        self.clf = fitted_pipeline[-1]
        self.feature_names_ = [str(n) for n in self.pre.get_feature_names_out()]
        groups = map_features_to_original(self.feature_names_, original_cols)
        present = set(groups)
        self.group_names_ = [c for c in original_cols if c in present] + \
                            [g for g in dict.fromkeys(groups) if g not in original_cols]
        index = {g: i for i, g in enumerate(self.group_names_)}
        self.G_ = np.zeros((len(groups), len(self.group_names_)))
        for j, g in enumerate(groups):
            self.G_[j, index[g]] = 1.0
        self.explainer_ = shap.TreeExplainer(self.clf)
        ev = np.atleast_1d(np.asarray(self.explainer_.expected_value, dtype=float))
        self.base_value_ = float(ev[-1])               # log-odds of the positive class (high risk)

    # ---- internals ---------------------------------------------------------------------------------
    def _transform(self, X):
        Xt = self.pre.transform(X)
        return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)

    def _raw_shap(self, Xt) -> np.ndarray:
        sv = self.explainer_.shap_values(Xt)
        if isinstance(sv, list):                         # older shap: one array per class
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                                 # newer shap may return (n, features, classes)
            sv = sv[:, :, -1]
        return sv

    # ---- public API --------------------------------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        """P(high risk) of the explained base model."""
        return self.clf.predict_proba(self._transform(X))[:, 1]

    def shap_by_feature(self, X) -> np.ndarray:
        """SHAP values (log-odds) summed per ORIGINAL feature, shape (n_rows, n_original_features)."""
        return self._raw_shap(self._transform(X)) @ self.G_

    def additivity_error(self, X) -> float:
        """Largest |sigmoid(base + sum(SHAP)) - model probability| over the rows. Should be ~0."""
        Xt = self._transform(X)
        z = self._raw_shap(Xt).sum(axis=1) + self.base_value_
        return float(np.max(np.abs(1.0 / (1.0 + np.exp(-z)) - self.clf.predict_proba(Xt)[:, 1])))


def top_factors(shap_row: np.ndarray, group_names: list[str], x_row: pd.Series, k: int = 3) -> list[dict]:
    """The k features with the largest |SHAP| for one customer."""
    order = np.argsort(-np.abs(shap_row))[:k]
    return [{
        "feature": group_names[i],
        "value": x_row[group_names[i]] if group_names[i] in x_row.index else None,
        "shap": float(shap_row[i]),
        "direction": "raises risk" if shap_row[i] > 0 else "lowers risk",
    } for i in order]


def format_factors(factors: list[dict]) -> str:
    """'duration=36 (+0.41); status=A11 (+0.30)'  - sign shows the push on risk (log-odds)."""
    return "; ".join(f"{f['feature']}={f['value']} ({f['shap']:+.2f})" for f in factors)


def global_importance(shap_groups: np.ndarray, group_names: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per original feature, largest first."""
    return (pd.DataFrame({"feature": group_names, "mean_abs_shap": np.abs(shap_groups).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
