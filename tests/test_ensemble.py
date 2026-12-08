import numpy as np
import pandas as pd

from src.data.load_data import GERMAN_CATEGORICAL, GERMAN_NUMERIC
from src.data.preprocess import build_preprocessor, split_train_val_test
from src.models.baselines import build_models
from src.models.ensemble import base_probabilities, build_soft_vote, build_stacking


def _toy(n=240):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.integers(1, 5, n) for c in GERMAN_NUMERIC})
    for c in GERMAN_CATEGORICAL:
        X[c] = rng.choice(["a", "b", "c"], n)
    y = pd.Series((X["duration"] + rng.normal(0, 1, n) > 3).astype(int))
    return X, y


def test_stacking_and_voting_give_valid_probabilities_and_base_hook():
    X, y = _toy()
    p = split_train_val_test(X, y, 0.6, 0.2, 0.2, seed=1)
    X_tr, y_tr = p["train"]
    X_val, _ = p["val"]
    pre = build_preprocessor(GERMAN_NUMERIC, GERMAN_CATEGORICAL)
    models = build_models(seed=1)

    stack = build_stacking(pre, models, seed=1, n_splits=3).fit(X_tr, y_tr)
    vote = build_soft_vote(pre, models).fit(X_tr, y_tr)
    for ens in (stack, vote):
        pr = ens.predict_proba(X_val)[:, 1]
        assert pr.shape == (len(X_val),) and ((pr >= 0) & (pr <= 1)).all()

    names, probs = base_probabilities(stack, X_val)
    assert probs.shape == (len(X_val), len(models)) and names == list(models)