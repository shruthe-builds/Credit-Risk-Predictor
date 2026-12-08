import numpy as np
import pandas as pd
import pytest

from src.data.currency import (DM_MAX, DM_MIN, INR_MAX, INR_MIN, dm_to_inr, inr_to_dm, rescale_amount_to_inr)


def test_endpoints_map_to_report_range():
    assert dm_to_inr(DM_MIN) == INR_MIN
    assert dm_to_inr(DM_MAX) == INR_MAX


def test_order_is_preserved():
    x = np.array([250, 700, 1655, 3000, 18424])
    y = dm_to_inr(x)
    assert (np.diff(y) > 0).all()


def test_round_trip_is_close():
    x = np.array([250.0, 1655.0, 3000.0, 18424.0])
    assert np.allclose(inr_to_dm(dm_to_inr(x)), x, atol=0.01)


def test_rescale_changes_only_amount_and_keeps_input():
    df = pd.DataFrame({"amount": [250, 3000, 18424], "age": [30, 40, 50]})
    out = rescale_amount_to_inr(df)
    assert list(out["age"]) == [30, 40, 50]
    assert out["amount"].min() == INR_MIN and out["amount"].max() == INR_MAX
    assert df["amount"].max() == 18424          # original untouched


def test_cannot_rescale_twice():
    df = pd.DataFrame({"amount": [250, 3000, 18424]})
    once = rescale_amount_to_inr(df)
    with pytest.raises(ValueError):
        rescale_amount_to_inr(once)
