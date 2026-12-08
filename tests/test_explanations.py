import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pytest.importorskip("shap")
pytest.importorskip("lightgbm")
from lightgbm import LGBMClassifier  # noqa: E402

from src.explainability.shap_explainer import (TreeShapExplainer, format_factors,  # noqa: E402
                                               map_features_to_original, top_factors)
from src.explainability.stability import (InputPerturbator, explanation_stability,  # noqa: E402
                                          rank_correlation, topk_jaccard)

NUM, CAT = ["amount", "age", "n_loans"], ["status", "other_status_x"]


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"amount": rng.normal(3000, 800, n), "age": rng.integers(20, 70, n),
                      "n_loans": rng.integers(1, 4, n),
                      "status": rng.choice(["A", "B", "C"], n), "other_status_x": rng.choice(["u", "v"], n)})
    z = 0.002 * (X["amount"] - 3000) - 0.03 * (X["age"] - 40) + (X["status"] == "A") * 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y


def _fitted(X, y):
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(sparse_output=False), CAT)])
    pipe = Pipeline([("pre", pre), ("clf", LGBMClassifier(n_estimators=60, max_depth=3, random_state=0, verbose=-1))])
    return pipe.fit(X, y)


def test_feature_mapping_prefers_longest_original_column():
    names = ["num__amount", "cat__status_A", "cat__other_status_x_u", "cat__status_B"]
    assert map_features_to_original(names, NUM + CAT) == ["amount", "status", "other_status_x", "status"]


def test_shap_is_additive_and_grouped_sum_is_exact():
    X, y = _toy()
    ex = TreeShapExplainer(_fitted(X, y), NUM + CAT)
    assert ex.additivity_error(X) < 1e-3
    g = ex.shap_by_feature(X)
    assert g.shape == (len(X), 5) and ex.group_names_ == NUM + CAT
    raw = ex._raw_shap(ex._transform(X))
    assert np.allclose(g.sum(axis=1), raw.sum(axis=1))


def test_top_factors_order_and_text():
    X, y = _toy()
    ex = TreeShapExplainer(_fitted(X, y), NUM + CAT)
    g = ex.shap_by_feature(X.iloc[:1])[0]
    f = top_factors(g, ex.group_names_, X.iloc[0], k=2)
    assert abs(f[0]["shap"]) >= abs(f[1]["shap"])
    assert f[0]["direction"] in ("raises risk", "lowers risk")
    assert f[0]["feature"] in format_factors(f)


def test_perturbator_keeps_shape_dtype_and_bounds():
    X, _ = _toy()
    pert = InputPerturbator(NUM).fit(X)
    Xp = pert.perturb(X, 0.5, np.random.default_rng(0))
    assert list(Xp.columns) == list(X.columns) and Xp.index.equals(X.index)
    assert (Xp["status"] == X["status"]).all()                      # categoricals untouched
    assert Xp["age"].dtype == X["age"].dtype and (Xp["age"] % 1 == 0).all()   # integer field stays integer
    assert Xp["amount"].between(X["amount"].min(), X["amount"].max()).all()
    assert not np.allclose(Xp["amount"], X["amount"])


def test_similarity_helpers():
    a = np.array([[3.0, 2.0, 1.0, 0.0]])
    assert topk_jaccard(a, a, 2)[0] == 1.0
    assert np.isclose(rank_correlation(a, a)[0], 1.0)
    assert np.isclose(rank_correlation(a, -a)[0], -1.0)
    assert topk_jaccard(a, a[:, ::-1], 2)[0] == 0.0
    flat = np.zeros((1, 4))
    assert rank_correlation(flat, flat)[0] == 1.0


def test_stability_is_one_without_noise_and_lower_with_big_noise():
    X, y = _toy()
    ex = TreeShapExplainer(_fitted(X, y), NUM + CAT)
    pert = InputPerturbator(NUM).fit(X)
    same = explanation_stability(ex, X.iloc[:60], pert, scale=0.0, n_rep=3)
    assert np.allclose(same["stability_score"], 1.0)
    noisy = explanation_stability(ex, X.iloc[:60], pert, scale=1.5, n_rep=5)
    assert noisy["stability_score"].mean() < 1.0
    assert noisy["stability_score"].between(0, 1).all()
