import pandas as pd
import pytest

from src.data.load_data import GERMAN_CATEGORICAL, GERMAN_NUMERIC, load_german_credit
from src.data.preprocess import build_preprocessor, split_train_val_test
from src.data.currency import dm_to_inr
UCI_ROWS = (
    "A11 6 A34 A43 1169 A65 A75 4 A93 A101 4 A121 67 A143 A152 2 A173 1 A192 A201 1\n"
    "A12 48 A32 A43 5951 A61 A73 2 A92 A101 2 A121 22 A143 A152 1 A173 1 A191 A201 2\n"
)


def test_uci_parser_maps_bad_to_high_risk(tmp_path):
    f = tmp_path / "german.data"
    f.write_text(UCI_ROWS)
    X, y = load_german_credit(f)
    assert X.shape == (2, 20)
    assert list(y) == [0, 1]                      # class 1 = good -> 0, class 2 = bad -> 1
    assert X["amount"].iloc[0] == dm_to_inr(1169)
    assert X["status"].iloc[0] == "A11"           # codes kept as categories


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="german.data"):
        load_german_credit(tmp_path / "german.data")


def _toy(n=200):
    import numpy as np
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.integers(1, 5, n) for c in GERMAN_NUMERIC})
    for c in GERMAN_CATEGORICAL:
        X[c] = rng.choice(["a", "b", "c"], n)
    y = pd.Series((rng.random(n) < 0.3).astype(int))
    return X, y


def test_split_is_disjoint_stratified_and_complete():
    X, y = _toy()
    p = split_train_val_test(X, y, 0.6, 0.2, 0.2, seed=1)
    idx = [set(v[0].index) for v in p.values()]
    assert idx[0].isdisjoint(idx[1]) and idx[0].isdisjoint(idx[2]) and idx[1].isdisjoint(idx[2])
    assert sum(len(i) for i in idx) == len(X)
    rates = [v[1].mean() for v in p.values()]
    assert max(rates) - min(rates) < 0.05


def test_preprocessor_fits_on_train_only_and_handles_unseen_category():
    X, y = _toy()
    p = split_train_val_test(X, y, 0.6, 0.2, 0.2, seed=1)
    pre = build_preprocessor(GERMAN_NUMERIC, GERMAN_CATEGORICAL).fit(p["train"][0])
    new = p["test"][0].copy()
    new.iloc[0, new.columns.get_loc("purpose")] = "never_seen"
    out = pre.transform(new)
    assert out.shape[0] == len(new) and not pd.DataFrame(out).isna().any().any()
