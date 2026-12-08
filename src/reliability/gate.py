"""Credit Risk Reliability Gate (CRRG): turns a prediction + reliability signals into an ACTION.

Four possible actions (the three outcomes of the project spec, with "automate" split by direction):
    AUTOMATE_APPROVE      predicted LOW risk  and reliable enough
    AUTOMATE_REJECT       predicted HIGH risk and reliable enough
    REFER_FOR_REVIEW      reliability below the threshold tau -> a human decides
    INSUFFICIENT_EVIDENCE the record itself is not one the model has the right to score
                          (data_flag is INVALID or OOD: missing fields, unseen category, gross range violation,
                          or statistically far from every training customer)

How the numbers are chosen (nothing is hand-tuned on test data):
  * decision threshold t : maximises balanced accuracy on out-of-fold development predictions.
                           Reason: 30% of customers are high risk, so plain accuracy at 0.5 rewards ignoring them.
  * reliability score    : 1 - P(this automated decision is wrong), from a logistic regression whose inputs are
                           the signals (confidence, model disagreement, data reliability, explanation stability).
                           Weights are LEARNED from out-of-fold errors, not invented, so a useless signal gets
                           a weight near zero.
  * referral threshold tau: set so that a TARGET share of valid records is automated (default 80%, i.e. a
                           20% referral budget). This is an operational parameter, not a statistical one: the
                           full coverage-vs-error curve is reported so any other operating point can be read off.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.explainability.shap_explainer import TreeShapExplainer, format_factors, top_factors
from src.explainability.stability import explanation_stability
from src.models.ensemble import base_probabilities
from src.reliability.uncertainty import ensemble_disagreement, prediction_confidence

ACTIONS = ("AUTOMATE_APPROVE", "AUTOMATE_REJECT", "REFER_FOR_REVIEW", "INSUFFICIENT_EVIDENCE")

# Which signals each ablation variant may use (C0 is the plain-confidence baseline).
VARIANT_COLUMNS = {
    "C0_confidence_only": ["confidence"],
    "C_plus_disagreement": ["confidence", "prob_std", "prob_range"],
    "D_plus_data_reliability": ["confidence", "prob_std", "prob_range", "data_reliability"],
    "E_full_CRRG": ["confidence", "prob_std", "prob_range", "data_reliability", "stability_score"],
}
FULL_VARIANT = "E_full_CRRG"
BASELINE_VARIANT = "C0_confidence_only"


def build_signal_frame(p_final, base_probs, data_scores: pd.DataFrame, stability, threshold: float) -> pd.DataFrame:
    """One row per customer, all signals side by side. Index follows `data_scores` (the input's index)."""
    p_final = np.asarray(p_final, dtype=float)
    dis = ensemble_disagreement(base_probs)
    F = pd.DataFrame(index=data_scores.index)
    F["p_final"] = p_final
    F["confidence"] = prediction_confidence(p_final, threshold)          # distance from the decision threshold
    F["prob_std"] = dis["prob_std"].to_numpy()
    F["prob_range"] = dis["prob_range"].to_numpy()
    F["data_reliability"] = data_scores["data_reliability"].to_numpy()
    F["data_flag"] = data_scores["data_flag"].to_numpy()
    F["stability_score"] = np.asarray(stability, dtype=float)
    return F


def select_decision_threshold(y, p, grid=None) -> tuple[float, float]:
    """Threshold with the best balanced accuracy (ties -> the one closest to 0.5). Returns (t, balanced_acc)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    grid = np.linspace(0.05, 0.95, 91) if grid is None else np.asarray(grid, dtype=float)
    scores = np.array([balanced_accuracy_score(y, (p >= t).astype(int)) for t in grid])
    cands = grid[np.isclose(scores, scores.max())]
    return float(cands[np.argmin(np.abs(cands - 0.5))]), float(scores.max())


def select_tau(reliability, valid_mask, target_coverage: float) -> float:
    """Threshold so that ~target_coverage of the VALID records have reliability >= tau."""
    r = np.asarray(reliability, dtype=float)[np.asarray(valid_mask, dtype=bool)]
    return float(np.quantile(r, 1.0 - target_coverage))


def decide_actions(p_final, reliability, data_flag, threshold: float, tau: float) -> np.ndarray:
    """Priority: invalid/OOD record -> insufficient evidence; else low reliability -> refer; else automate."""
    p_final, reliability, data_flag = np.asarray(p_final), np.asarray(reliability), np.asarray(data_flag)
    action = np.where(p_final >= threshold, "AUTOMATE_REJECT", "AUTOMATE_APPROVE").astype(object)
    action[reliability < tau] = "REFER_FOR_REVIEW"
    action[data_flag != "OK"] = "INSUFFICIENT_EVIDENCE"
    return action.astype(str)


class ReliabilityCombiner:
    """Learns how much each signal says about 'will the automated decision be wrong?' (logistic regression)."""

    def __init__(self, cols: list[str], C: float = 1.0):
        self.cols = list(cols)
        self.C = C

    def fit(self, F: pd.DataFrame, errors) -> "ReliabilityCombiner":
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.model_.fit(F[self.cols].to_numpy(dtype=float), np.asarray(errors))
        return self

    def score(self, F: pd.DataFrame) -> np.ndarray:
        """Reliability in [0, 1]; higher = safer to automate."""
        return 1.0 - self.model_.predict_proba(F[self.cols].to_numpy(dtype=float))[:, 1]

    def weights(self) -> dict[str, float]:
        """Coefficients on standardised signals. NEGATIVE = more of this signal means FEWER errors (useful)."""
        return {c: float(w) for c, w in zip(self.cols, self.model_[-1].coef_.ravel())}


class CRRGGate:
    """Everything needed to assess new customers. Built and saved by scripts/stepD_gate_experiments.py."""

    def __init__(self, stack, calibrator, scorer, perturbator, combiner: ReliabilityCombiner,
                 decision_threshold: float, tau: float, numeric_cols: list[str], categorical_cols: list[str],
                 explain_model: str = "lightgbm", stability_fill: float = 0.5, stability_scale: float = 0.05,
                 stability_reps: int = 20, stability_k: int = 5, seed: int = 0):
        self.stack, self.calibrator, self.scorer = stack, calibrator, scorer
        self.perturbator, self.combiner = perturbator, combiner
        self.decision_threshold, self.tau = float(decision_threshold), float(tau)
        self.numeric_cols, self.categorical_cols = list(numeric_cols), list(categorical_cols)
        self.explain_model, self.stability_fill = explain_model, stability_fill
        self.stability_scale, self.stability_reps, self.stability_k, self.seed = stability_scale, stability_reps, stability_k, seed
        self._explainer = None

    def __getstate__(self):                      # the SHAP explainer is rebuilt on demand, not pickled
        state = self.__dict__.copy()
        state["_explainer"] = None
        return state

    @property
    def explainer(self) -> TreeShapExplainer:
        if getattr(self, "_explainer", None) is None:
            name = self.explain_model if self.explain_model in self.stack.named_estimators_ else "xgboost"
            self._explainer = TreeShapExplainer(self.stack.named_estimators_[name], self.numeric_cols + self.categorical_cols)
        return self._explainer

    def signals(self, X: pd.DataFrame, with_stability: bool = True) -> pd.DataFrame:
        _, P = base_probabilities(self.stack, X)
        p_final = np.clip(np.asarray(self.calibrator.predict(self.stack.predict_proba(X)[:, 1]), dtype=float), 0.0, 1.0)
        if with_stability:
            stab = explanation_stability(self.explainer, X, self.perturbator, self.stability_scale,
                                         self.stability_reps, self.stability_k, self.seed)["stability_score"].to_numpy()
        else:                                    # fast path: neutral value, only for bulk scoring where it is not needed
            stab = np.full(len(X), self.stability_fill)
        return build_signal_frame(p_final, P, self.scorer.score(X), stab, self.decision_threshold)

    def assess(self, X: pd.DataFrame, with_stability: bool = True, with_factors: bool = True) -> pd.DataFrame:
        F = self.signals(X, with_stability)
        F["reliability"] = self.combiner.score(F)
        F["predicted_risk"] = np.where(F["p_final"] >= self.decision_threshold, "HIGH", "LOW")
        F["action"] = decide_actions(F["p_final"], F["reliability"], F["data_flag"], self.decision_threshold, self.tau)
        if with_factors:
            sg = self.explainer.shap_by_feature(X)
            F["top_factors"] = [format_factors(top_factors(sg[i], self.explainer.group_names_, X.iloc[i], 3))
                                for i in range(len(X))]
        return F
