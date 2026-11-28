"""Compare generated results with the shipped reference tables.

Every file under ``reference/`` (``reference/historical_rule_a/`` when ``LRR_HX_RULE=A``,
excluding that subfolder otherwise) is matched with the file at the same relative path under
``results/``. Numeric cells must agree to a relative tolerance of 1e-9 (absolute 1e-12);
text cells, column names, and row order must match exactly.

    python -m lrr.verify [group ...]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from lrr.hx import RULE
from lrr.paths import REFERENCE, REFERENCE_RULE_A, RESULTS

REF_ROOT = REFERENCE if RULE == "B" else REFERENCE_RULE_A

RTOL, ATOL = 1e-9, 1e-12


def compare_frames(ref: pd.DataFrame, new: pd.DataFrame) -> str | None:
    if list(ref.columns) != list(new.columns):
        return "column mismatch"
    if len(ref) != len(new):
        return f"row count {len(ref)} vs {len(new)}"
    for col in ref.columns:
        a, b = ref[col], new[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            same = (np.isnan(av) & np.isnan(bv)) | np.isclose(av, bv, rtol=RTOL, atol=ATOL, equal_nan=True)
            if not same.all():
                i = int(np.flatnonzero(~same)[0])
                return f"column {col!r} row {i}: {av[i]!r} vs {bv[i]!r}"
        else:
            sa, sb = a.astype(str).to_numpy(), b.astype(str).to_numpy()
            if not (sa == sb).all():
                i = int(np.flatnonzero(sa != sb)[0])
                return f"column {col!r} row {i}: {sa[i]!r} vs {sb[i]!r}"
    return None


def compare_json(a, b, path="") -> str | None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ"
        for k in a:
            r = compare_json(a[k], b[k], f"{path}/{k}")
            if r:
                return r
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            r = compare_json(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return None if np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True) else f"{path}: {a!r} vs {b!r}"
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def check(ref_path, new_path) -> str | None:
    if ref_path.suffix == ".csv":
        return compare_frames(pd.read_csv(ref_path), pd.read_csv(new_path))
    if ref_path.suffix == ".parquet":
        return compare_frames(pd.read_parquet(ref_path), pd.read_parquet(new_path))
    if ref_path.suffix == ".json":
        return compare_json(json.loads(ref_path.read_text()), json.loads(new_path.read_text()))
    return None


def main(groups: list[str]) -> int:
    files = sorted(p for p in REF_ROOT.rglob("*") if p.is_file() and p.suffix in {".csv", ".parquet", ".json"}
                   and (RULE == "A" or "historical_rule_a" not in p.parts))
    if groups:
        files = [p for p in files if p.relative_to(REF_ROOT).parts[0] in groups]
    failures = missing = 0
    for ref in files:
        rel = ref.relative_to(REF_ROOT)
        new = RESULTS / rel
        if not new.exists():
            print(f"MISSING   {rel}")
            missing += 1
            continue
        problem = check(ref, new)
        if problem:
            print(f"DIFFERS   {rel}  ({problem})")
            failures += 1
        else:
            print(f"match     {rel}")
    total = len(files)
    print(f"\n{total - failures - missing}/{total} reference files reproduced "
          f"({failures} differ, {missing} missing)")
    return 1 if failures or missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
