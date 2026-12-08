import numpy as np
import pandas as pd
import pytest

from src.evaluation.signal_eval import (
    aurc, confidence, error_auroc, error_vector, oof_combine, paired_aurc_improvement, risk_coverage,
)
from src.reliability.data_reliability import DataReliabilityScorer, corrupt_rows

NUM = ["a", "b", "c"]
CAT = ["d", "e"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    a = rng.normal(50, 10, n)
    X = pd.DataFrame({
        "a": a,
        "b": a * 2 + rng.normal(0, 3, n),          # correlated with a
        "c": rng.integers(1, 5, n).astype(float),
        "d": rng.choice(["x", "y", "z"], n),
        "e": rng.choice(["p", "q"], n),
    })
    return X.iloc[:300].reset_index(drop=True), X.iloc[300:].reset_index(drop=True)


@pytest.fixture(scope="module")
def scorer(data):
    return DataReliabilityScorer(NUM, CAT, seed=1, n_estimators=100).fit(data[0])


def test_output_columns_and_ranges(scorer, data):
    s = scorer.score(data[1])
    assert len(s) == len(data[1])
    assert s["data_reliability"].between(0, 1).all()
    assert s["ood_pct"].between(0, 1).all()
    assert set(s["data_flag"]) <= {"OK", "OOD", "INVALID"}


def test_clean_rows_mostly_ok(scorer, data):
    s = scorer.score(data[1])
    assert (s["data_flag"] == "OK").mean() > 0.9


def test_unseen_category_is_invalid(scorer, data):
    X = data[1].copy()
    X.loc[0, "d"] = "NEVER_SEEN"
    s = scorer.score(X)
    assert s.loc[0, "n_unseen_categories"] == 1
    assert s.loc[0, "data_flag"] == "INVALID" and s.loc[0, "data_reliability"] == 0.0


def test_gross_range_violation_is_invalid(scorer, data):
    X = data[1].copy()
    X.loc[1, "a"] = 5000.0
    s = scorer.score(X)
    assert s.loc[1, "n_range_violations"] >= 1 and s.loc[1, "data_reliability"] == 0.0


def test_missing_is_counted_and_scored_without_crashing(scorer, data):
    X = data[1].copy()
    X.loc[2, ["a", "d"]] = np.nan
    s = scorer.score(X)
    assert s.loc[2, "n_missing"] == 2
    assert 0.0 <= s.loc[2, "data_reliability"] <= 1.0


def test_heavily_missing_row_is_invalid(scorer, data):
    X = data[1].copy()
    X.loc[4, ["a", "b", "c", "d"]] = np.nan          # 4 of 5 cells empty
    s = scorer.score(X)
    assert s.loc[4, "data_flag"] == "INVALID" and s.loc[4, "data_reliability"] == 0.0


def test_missing_penalty_applies_to_typical_row(scorer, data):
    """Imputation can make a row look MORE typical, so the explicit missing penalty matters:
    a row at the training medians gets (1 - ood_pct) * (1 - missing_fraction)."""
    X = data[1].iloc[:1].copy()
    X["a"], X["b"], X["c"], X["d"], X["e"] = 50.0, 100.0, 3.0, "x", "p"
    full = scorer.score(X).loc[0, "data_reliability"]
    X.loc[0, ["d", "e"]] = np.nan                     # blank two categoricals (imputed to the mode "x"/"p")
    part = scorer.score(X).loc[0, "data_reliability"]
    assert part <= full + 1e-9


def test_broken_correlation_scores_as_more_anomalous(scorer, data):
    """a and b are strongly correlated; a row with an inconsistent pair should look more unusual."""
    X = data[1].copy()
    X.loc[3, "a"], X.loc[3, "b"] = 70.0, 80.0   # b should be ~140 when a=70
    s = scorer.score(X)
    assert s.loc[3, "mahalanobis_pct"] > 0.95


def test_score_before_fit_raises(data):
    with pytest.raises(RuntimeError):
        DataReliabilityScorer(NUM, CAT).score(data[1])


@pytest.mark.parametrize("kind", ["extreme_values", "implausible_combo", "missing", "unseen_category"])
def test_corruptions_run_and_keep_shape(kind, data):
    Xc = corrupt_rows(data[1], kind, NUM, CAT, seed=0)
    assert Xc.shape == data[1].shape


def test_corrupted_inputs_score_lower(scorer, data):
    clean = scorer.score(data[1])["data_reliability"].mean()
    for kind in ["extreme_values", "unseen_category"]:
        bad = scorer.score(corrupt_rows(data[1], kind, NUM, CAT))["data_reliability"].mean()
        assert bad < clean


def test_unknown_corruption_raises(data):
    with pytest.raises(ValueError):
        corrupt_rows(data[1], "nope", NUM, CAT)


# ------------------------------------------------------------------ signal_eval
def test_aurc_perfect_vs_worst_ranking():
    err = np.array([0, 0, 0, 1, 1])
    perfect = np.array([5, 4, 3, 2, 1])   # most reliable first = the correct ones
    worst = perfect[::-1]
    assert aurc(perfect, err) < aurc(worst, err)


def test_risk_coverage_full_coverage_equals_error_rate():
    err = np.array([0, 1, 0, 0])
    cov, risk = risk_coverage(np.array([0.9, 0.1, 0.8, 0.7]), err)
    assert cov[-1] == 1.0 and risk[-1] == pytest.approx(err.mean())


def test_error_auroc_direction():
    err = np.array([0, 0, 1, 1])
    assert error_auroc(np.array([0.9, 0.8, 0.2, 0.1]), err) == 1.0


def test_confidence_and_error_vector():
    assert confidence(np.array([0.5, 1.0, 0.0])).tolist() == [0.0, 1.0, 1.0]
    assert error_vector(np.array([1, 0]), np.array([0.2, 0.2])).tolist() == [1, 0]


def test_oof_combine_shape_and_range():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(100, 2))
    e = (f[:, 0] + rng.normal(size=100) > 0).astype(int)
    r = oof_combine(f, e, seed=0)
    assert r.shape == (100,) and ((r >= 0) & (r <= 1)).all()


def test_paired_improvement_identical_signals_is_zero():
    rng = np.random.default_rng(0)
    rel = rng.random(80)
    err = (rng.random(80) < 0.3).astype(int)
    out = paired_aurc_improvement(rel, rel, err, n_boot=50)
    assert out["aurc_improvement"] == 0.0 and "includes 0" in out["verdict"]