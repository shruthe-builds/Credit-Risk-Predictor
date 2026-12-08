import numpy as np
import pandas as pd

from src.evaluation.gate_eval import reliability_for_variant, summarize_variants
from src.reliability.gate import (BASELINE_VARIANT, VARIANT_COLUMNS, ReliabilityCombiner, build_signal_frame,
                                  decide_actions, select_decision_threshold, select_tau)


def test_decision_threshold_finds_the_separating_cut():
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.02, 0.28, 50), np.linspace(0.32, 0.9, 50)])
    t, ba = select_decision_threshold(y, p)
    assert 0.28 < t <= 0.32 and ba == 1.0


def test_tau_gives_the_requested_coverage_on_valid_rows_only():
    rng = np.random.default_rng(0)
    rel = rng.uniform(0, 1, 1000)
    valid = np.ones(1000, dtype=bool)
    valid[:100] = False
    tau = select_tau(rel, valid, 0.8)
    assert abs((rel[valid] >= tau).mean() - 0.8) < 0.01


def test_actions_have_the_documented_priority():
    p = np.array([0.1, 0.9, 0.1, 0.9, 0.1])
    rel = np.array([0.9, 0.9, 0.2, 0.2, 0.9])
    flag = np.array(["OK", "OK", "OK", "OK", "INVALID"])
    act = decide_actions(p, rel, flag, threshold=0.5, tau=0.5)
    assert act.tolist() == ["AUTOMATE_APPROVE", "AUTOMATE_REJECT", "REFER_FOR_REVIEW", "REFER_FOR_REVIEW",
                            "INSUFFICIENT_EVIDENCE"]
    assert decide_actions(np.array([0.5]), np.array([0.9]), np.array(["OK"]), 0.5, 0.5)[0] == "AUTOMATE_REJECT"


def test_signal_frame_columns_and_confidence_scale():
    data = pd.DataFrame({"data_reliability": [0.9, 0.4], "data_flag": ["OK", "OOD"]}, index=[10, 11])
    P = np.array([[0.1, 0.12, 0.08, 0.1], [0.9, 0.7, 0.8, 0.95]])
    F = build_signal_frame([0.1, 0.9], P, data, [0.9, 0.8], threshold=0.5)
    assert list(F.index) == [10, 11]
    assert np.allclose(F["confidence"], [0.8, 0.8])
    assert set(["p_final", "confidence", "prob_std", "prob_range", "data_reliability", "data_flag",
                "stability_score"]) <= set(F.columns)


def _frame(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    useful, noise = rng.normal(size=n), rng.normal(size=n)
    err = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * useful - 1.0)))).astype(int)   # more 'useful' -> more errors
    F = pd.DataFrame({"confidence": rng.uniform(size=n), "prob_std": useful, "prob_range": noise,
                      "data_reliability": rng.uniform(size=n), "stability_score": rng.uniform(size=n)})
    return F, err


def test_combiner_weights_the_informative_signal_and_scores_in_unit_interval():
    F, err = _frame()
    comb = ReliabilityCombiner(["confidence", "prob_std", "prob_range"]).fit(F, err)
    w = comb.weights()
    assert w["prob_std"] > 5 * abs(w["prob_range"]) and w["prob_std"] > 0       # useful signal dominates the noise
    r = comb.score(F)
    assert r.min() >= 0 and r.max() <= 1


def test_variant_reliability_confidence_is_identity_and_oof_has_right_shape():
    F, err = _frame()
    assert np.array_equal(reliability_for_variant(["confidence"], F, err), F["confidence"].to_numpy())
    r = reliability_for_variant(["confidence", "prob_std"], F, err, seed=1)
    assert r.shape == (len(F),) and np.isfinite(r).all()


def test_summarize_variants_structure_and_baseline_row():
    F, err = _frame(600)
    rel = {v: reliability_for_variant(c, F, err, seed=1) for v, c in VARIANT_COLUMNS.items()}
    tab = summarize_variants(rel, err, n_boot=60, seed=1)
    assert tab["variant"].iloc[0].startswith("no_referral")
    assert abs(tab["aurc"].iloc[0] - err.mean()) < 1e-12
    base = tab[tab["variant"] == BASELINE_VARIANT].iloc[0]
    assert pd.isna(base["aurc_improvement_vs_confidence"])
    assert tab[tab["variant"] != BASELINE_VARIANT]["verdict"].dropna().str.startswith("CI").all()
