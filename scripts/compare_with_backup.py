"""Compare the current results with the DM-scale backup, to see what the rupee rescale changed.

Run from the project root:  python scripts/compare_with_backup.py
Reads reports/results (new) and reports_backup_DM/results (old). Prints, for every CSV and JSON file the two
folders share, the largest absolute difference between matching numbers. 0 means identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = ROOT / "reports" / "results", ROOT / "reports_backup_DM" / "results"


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix[:-1]] = float(obj)
    return out


def diff_csv(a: Path, b: Path):
    x, y = pd.read_csv(a), pd.read_csv(b)
    if x.shape != y.shape:
        return None, f"shape differs {x.shape} vs {y.shape}"
    nx, ny = x.select_dtypes("number"), y.select_dtypes("number")
    common = [c for c in nx.columns if c in ny.columns]
    if not common:
        return 0.0, "no numeric columns"
    d = (nx[common].to_numpy(float) - ny[common].to_numpy(float))
    d = np.nan_to_num(d)
    return float(np.abs(d).max()), ""


def diff_json(a: Path, b: Path):
    fx, fy = flatten(json.loads(a.read_text())), flatten(json.loads(b.read_text()))
    keys = [k for k in fx if k in fy]
    if not keys:
        return 0.0, "no numeric fields"
    worst = max(keys, key=lambda k: abs(fx[k] - fy[k]))
    return abs(fx[worst] - fy[worst]), f"largest at {worst}"


def main() -> int:
    if not OLD.exists() or not NEW.exists():
        print(f"Need both folders:\n  {NEW}\n  {OLD}")
        return 1
    rows = []
    for new_file in sorted(NEW.iterdir()):
        old_file = OLD / new_file.name
        if not old_file.exists() or new_file.suffix not in {".csv", ".json"}:
            continue
        fn = diff_csv if new_file.suffix == ".csv" else diff_json
        try:
            d, note = fn(new_file, old_file)
        except Exception as exc:                      # report, never crash the comparison
            d, note = None, f"could not compare ({exc})"
        rows.append((new_file.name, d, note))
    width = max(len(r[0]) for r in rows) if rows else 10
    print(f"{'file':<{width}}  largest difference")
    for name, d, note in rows:
        shown = "n/a" if d is None else ("identical" if d == 0 else f"{d:.6g}")
        print(f"{name:<{width}}  {shown}  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
