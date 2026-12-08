"""Dataset loading. Every loader returns (X, y) with y = 1 meaning HIGH RISK (bad credit / default).

Keeping one convention across datasets means the rest of the pipeline never needs to
know which dataset it is working with.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger
from src.data.currency import rescale_amount_to_inr

log = get_logger(__name__)

# Statlog (German Credit Data), UCI. File: german.data (space separated, no header).
# Attribute order A1..A20 followed by the class label (1 = good, 2 = bad).
GERMAN_COLUMNS = [
    "status", "duration", "credit_history", "purpose", "amount", "savings",
    "employment_duration", "installment_rate", "personal_status_sex", "other_debtors",
    "present_residence", "property", "age", "other_installment_plans", "housing",
    "number_credits", "job", "people_liable", "telephone", "foreign_worker",
]
GERMAN_NUMERIC = ["duration", "amount", "installment_rate", "present_residence",
                  "age", "number_credits", "people_liable"]
GERMAN_CATEGORICAL = [c for c in GERMAN_COLUMNS if c not in GERMAN_NUMERIC]
TARGET = "high_risk"


def load_german_credit(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load German Credit from either the original UCI `german.data` or a labelled CSV.

    Target mapping (documented because the sources disagree):
      * UCI german.data : class 1 = good, 2 = bad   -> high_risk = (class == 2)
      * labelled CSV    : credit_risk 1 = good, 0 = bad -> high_risk = (credit_risk == 0)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'Statlog (German Credit Data)' from UCI "
            "(archive.ics.uci.edu/dataset/144) and place german.data in data/raw/."
        )

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if "credit_risk" not in df.columns:
            raise ValueError("CSV must contain a 'credit_risk' column (1 = good, 0 = bad).")
        y = (df.pop("credit_risk") == 0).astype(int)
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_COLUMNS + ["cls"], engine="python")
        y = (df.pop("cls") == 2).astype(int)

    df = df[GERMAN_COLUMNS]
    df = rescale_amount_to_inr(df)  # amounts rescaled from DM to INR, as stated in the report
    # Categorical codes must be treated as categories, never as numbers.
    df[GERMAN_CATEGORICAL] = df[GERMAN_CATEGORICAL].astype(str)
    y.name = TARGET
    log.info("Loaded German Credit: %d rows, %d features, high-risk rate %.3f", len(df), df.shape[1], y.mean())
    return df.reset_index(drop=True), y.reset_index(drop=True)


def load_dataset(name: str, raw_dir: Path, raw_file: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Dataset registry. Returns X, y, numeric_cols, categorical_cols."""
    if name == "german_credit":
        X, y = load_german_credit(Path(raw_dir) / raw_file)
        return X, y, GERMAN_NUMERIC, GERMAN_CATEGORICAL
    if name in {"home_credit", "taiwan_default"}:
        raise NotImplementedError(f"Loader for '{name}' is added in a later phase.")
    raise ValueError(f"Unknown dataset '{name}'")
