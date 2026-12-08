import numpy as np
import pytest

from src.evaluation.coverage_error import aurc, risk_at_coverage, risk_coverage_curve
from src.reliability.uncertainty import (
    ensemble_disagreement,
    prediction_confidence,
    prediction_errors,
    validate_probability_matrix,
)


def test_disagreement_is_zero_when_models_agree():
    P = np.array([[0.7, 0.7, 0.7, 0.7], [0.1, 0.1, 0.1, 0.1]])
    d = ensemble_disagreement(P)
    assert np.allclose(d["prob_std"], 0) and np.allclose(d["prob_range"], 0)


def test_disagreement_known_values():
    # Spec example: 0.42 / 0.79 / 0.65 disagree more than 0.71 / 0.73 / 0.72
    P = np.array([[0.71, 0.73, 0.72], [0.42, 0.79, 0.65]])
    d = ensemble_disagreement(P)
    assert d["prob_std"][1] > d["prob_std"][0]
    assert d["prob_range"][0] == pytest.approx(0.02)
    assert d["prob_range"][1] == pytest.approx(0.37)
    assert d["prob_std"][0] == pytest.approx(np.std([0.71, 0.73, 0.72]))  # population std (ddof=0)


@pytest.mark.parametrize(
    "bad",
    [np.array([0.1, 0.2]), np.array([[0.5]]), np.array([[0.5, np.nan]]), np.array([[0.5, 1.2]])],
)
def test_invalid_probability_matrices_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_probability_matrix(bad)


def test_confidence_range_and_symmetry():
    p = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    c = prediction_confidence(p, 0.5)
    assert np.allclose(c, [1.0, 0.5, 0.0, 0.5, 1.0])
    assert c.min() >= 0 and c.max() <= 1


def test_confidence_with_other_threshold_is_zero_at_threshold():
    c = prediction_confidence(np.array([0.3, 0.0, 1.0]), threshold=0.3)
    assert c[0] == pytest.approx(0.0) and c[1] == pytest.approx(1.0) and c[2] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        prediction_confidence(np.array([0.5]), threshold=1.0)


def test_prediction_errors():
    p = np.array([0.9, 0.1, 0.6, 0.4])
    y = np.array([1, 0, 0, 1])
    assert list(prediction_errors(p, y, 0.5)) == [0, 0, 1, 1]


def test_perfect_ranking_beats_random_and_curve_ends_at_overall_error():
    rng = np.random.default_rng(0)
    error = (rng.random(400) < 0.25).astype(int)
    perfect = error.astype(float)             # refer exactly the wrong cases first
    random_score = rng.random(400)
    cov, risk = risk_coverage_curve(error, perfect)
    assert cov[-1] == 1.0 and risk[-1] == pytest.approx(error.mean())
    assert risk[int(0.7 * 400) - 1] == 0.0    # 70% coverage < share of correct cases (75%) -> no errors
    assert aurc(error, perfect) < aurc(error, random_score)
    # random ranking should sit near the overall error rate
    assert abs(aurc(error, random_score) - error.mean()) < 0.05


def test_risk_at_coverage_matches_manual_calculation():
    error = np.array([0, 0, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.9, 0.3, 0.8])   # order of reliability: idx 0,1,3,4,2
    # keep 3 most reliable -> errors [0,0,0] -> risk 0 ; keep 4 -> [0,0,0,1] -> 0.25
    assert risk_at_coverage(error, score, 0.6) == 0.0
    assert risk_at_coverage(error, score, 0.8) == pytest.approx(0.25)
    assert risk_at_coverage(error, score, 1.0) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        risk_at_coverage(error, score, 0.0)


def test_risk_coverage_input_validation():
    with pytest.raises(ValueError):
        risk_coverage_curve(np.array([0, 1]), np.array([0.1]))