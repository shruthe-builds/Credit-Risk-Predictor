"""Leakage-safe splitting and preprocessing.

Rules enforced here:
  1. The split happens BEFORE anything is fitted.
  2. The preprocessor is built unfitted; callers fit it on TRAIN only.
  3. Validation is for calibration/threshold selection; test is untouched until final evaluation.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_train_val_test(
    X: pd.DataFrame, y: pd.Series, train_size: float, val_size: float, test_size: float, seed: int
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Stratified train/validation/test split (stratified so the class ratio is preserved)."""
    if abs(train_size + val_size + test_size - 1.0) > 1e-9:
        raise ValueError("train/val/test sizes must sum to 1")
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, train_size=train_size, stratify=y, random_state=seed)
    val_frac = val_size / (val_size + test_size)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, train_size=val_frac, stratify=y_tmp, random_state=seed)
    return {"train": (X_tr, y_tr), "val": (X_val, y_val), "test": (X_te, y_te)}


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Unfitted preprocessor: impute + scale numerics, impute + one-hot categoricals.

    Scaling matters for Logistic Regression; tree models are indifferent to it, so one shared
    preprocessor keeps the comparison between models fair.
    handle_unknown='ignore' stops unseen categories at inference time from crashing the app.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, numeric_cols), ("cat", categorical, categorical_cols)])
