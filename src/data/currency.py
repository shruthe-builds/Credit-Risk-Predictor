"""Linear rescaling of the German Credit 'amount' column from Deutsche Marks (DM) to rupees (INR).

The report states that credit amounts are rescaled to span Rs 3 lakh to Rs 25 crore. This is a straight-line
(affine) rescale of the dataset's fixed minimum and maximum, not a currency conversion:

    amount_inr = INR_MIN + (amount_dm - DM_MIN) * (INR_MAX - INR_MIN) / (DM_MAX - DM_MIN)

Because it is affine and order-preserving, standardised and tree-based models, the outlier detectors and the
gate behave the same as on the original scale. The constants are the dataset's fixed limits and are never
computed from the data passed in, so one record entered in the app is rescaled exactly like the training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DM_MIN, DM_MAX = 250.0, 18424.0              # German Credit 'amount' range, in DM
INR_MIN, INR_MAX = 300_000.0, 250_000_000.0  # Rs 3 lakh to Rs 25 crore

_SLOPE = (INR_MAX - INR_MIN) / (DM_MAX - DM_MIN)


def dm_to_inr(x):
    """DM amount(s) -> rupees, rounded to whole rupees."""
    return np.round(INR_MIN + (np.asarray(x, dtype=float) - DM_MIN) * _SLOPE)


def inr_to_dm(x):
    """Inverse of dm_to_inr (for checking only)."""
    return DM_MIN + (np.asarray(x, dtype=float) - INR_MIN) / _SLOPE


def rescale_amount_to_inr(df: pd.DataFrame, column: str = "amount") -> pd.DataFrame:
    """Return a copy of df with `column` rescaled to rupees.

    Raises if the column already looks rescaled, so the conversion cannot be applied twice by mistake.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found.")
    if float(df[column].max()) > DM_MAX * 1.01:
        raise ValueError(f"'{column}' has values above {DM_MAX:.0f}; it looks already rescaled to INR.")
    out = df.copy()
    out[column] = dm_to_inr(out[column].to_numpy())
    return out
