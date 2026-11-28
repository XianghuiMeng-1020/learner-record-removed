"""HarvardX event-count rule.

Rule B (default, primary analysis)
    ``viewed = 0`` with a missing ``nevents`` becomes zero; every observed count is kept,
    including positive counts on ``viewed = 0`` rows. Rows with ``viewed = 1`` and a
    missing ``nevents`` are excluded from the activity-outcome slope.

Rule A (historical implementation, kept as a sensitivity diagnostic)
    every ``viewed = 0`` row is set to zero, which also overwrites observed positive
    counts (49,769 rows).

Select with the environment variable ``LRR_HX_RULE`` (``B`` or ``A``; default ``B``).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

RULE = os.environ.get("LRR_HX_RULE", "B").strip().upper()
if RULE not in {"A", "B"}:
    raise SystemExit(f"LRR_HX_RULE must be 'A' or 'B', got {RULE!r}")


def parse_counts(nevents: pd.Series) -> np.ndarray:
    return pd.to_numeric(nevents.replace({"": np.nan, "NA": np.nan}), errors="coerce").to_numpy()


def event_counts(viewed: pd.Series, nevents: pd.Series, rule: str | None = None):
    """Return ``(counts, use)``.

    ``counts`` holds the event count per row after the rule is applied (NaN where still
    missing); ``use`` marks the rows that enter the slope analysis (not ``viewed = 1`` with
    a missing count).
    """
    rule = (rule or RULE).upper()
    viewed0 = (viewed == "0").to_numpy()
    nev = parse_counts(nevents)
    blank = ~np.isfinite(nev)
    use = ~((viewed == "1").to_numpy() & blank)
    counts = nev.copy()
    if rule == "A":
        counts[viewed0] = 0.0
    else:
        counts[viewed0 & blank] = 0.0
    return counts, use
