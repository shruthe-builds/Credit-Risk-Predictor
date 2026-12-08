"""Basic data validation. Returns a report instead of silently fixing things."""
from __future__ import annotations

import pandas as pd


def validate_dataset(X: pd.DataFrame, y: pd.Series, numeric_cols: list[str], categorical_cols: list[str]) -> dict:
    report: dict = {
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "missing_total": int(X.isna().sum().sum()),
        "missing_by_column": {c: int(v) for c, v in X.isna().sum().items() if v > 0},
        "duplicate_rows": int(X.duplicated().sum()),
        "target_values": sorted(int(v) for v in y.unique()),
        "target_counts": {int(k): int(v) for k, v in y.value_counts().items()},
        "high_risk_rate": float(y.mean()),
        "numeric_summary": X[numeric_cols].describe().round(2).to_dict(),
        "categorical_cardinality": {c: int(X[c].nunique()) for c in categorical_cols},
    }
    problems = []
    if set(report["target_values"]) - {0, 1}:
        problems.append("target is not binary 0/1")
    if len(X) != len(y):
        problems.append("X and y lengths differ")
    for c in numeric_cols:
        if not pd.api.types.is_numeric_dtype(X[c]):
            problems.append(f"numeric column {c} is not numeric")
    report["problems"] = problems
    report["ok"] = not problems
    return report
