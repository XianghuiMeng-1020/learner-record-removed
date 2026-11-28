#!/usr/bin/env python3
"""Regenerate manuscript-facing primary summary tables from verified artifacts.

Reads ``reference/`` (Rule B primary) and ``reference/supplement/hx_rule_b/`` and writes
``results/reported/`` CSV tables used in the README and camera-ready numerical targets.
Does not re-run Monte Carlo experiments.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
HX = REF / "supplement" / "hx_rule_b"
OUT = Path(__import__("os").environ.get("LRR_RESULTS", ROOT / "results")).resolve() / "reported"
OUT.mkdir(parents=True, exist_ok=True)

BASE = pd.read_csv(REF / "primary" / "baseline_point.csv")
GRID = pd.read_csv(HX / "grid_summary.csv")
REL = pd.read_csv(HX / "random_relative_20.csv")
LOCAL = pd.read_csv(HX / "local_20.csv")
MATCH = json.loads((HX / "matching_rule_b.json").read_text())
VAL = json.loads((HX / "validation_rule_b.json").read_text())
SPOT = json.loads((HX / "rule_a_spotcheck.json").read_text())

# Focal 20% R2 under Rule B
cell = GRID[(GRID.rule == "B") & (GRID.grid == "primary") & (GRID.scenario == "R2") & np.isclose(GRID.fraction, 0.2)].iloc[0]
hx_base = float(BASE.loc[(BASE.dataset == "HX") & (BASE.finding == "B"), "estimate"].iloc[0])

rq1 = pd.DataFrame([
    {"dataset": "OULAD", "persons": 28785, "rows": 32593, "units": 22, "baseline_A": 0.144, "baseline_B": -0.255,
     "pool_share": 0.201, "row_removed": 0.188, "activity_removed": 0.0025, "unsuc_removed": 0.305, "zero_removed": 0.864,
     "pool_influence": 0.285, "influence_removed": 0.283, "signed_slope_move": -0.0496},
    {"dataset": "XuetangX", "persons": 79186, "rows": 120542, "units": 39, "baseline_A": 0.305, "baseline_B": -0.286,
     "pool_share": 0.263, "row_removed": 0.149, "activity_removed": 0.0, "unsuc_removed": 0.158, "zero_removed": 0.488,
     "pool_influence": 0.294, "influence_removed": 0.224, "signed_slope_move": -0.0703},
    {"dataset": "HarvardX", "persons": 301609, "rows": 338223, "units": 5, "baseline_A": 0.427,
     "baseline_B": hx_base, "pool_share": SPOT["pools"]["rule_B_pool"] / 301609,
     "row_removed": float(cell.median_row_share), "activity_removed": float(cell.median_activity_share),
     "unsuc_removed": float(cell.median_unsuc_share), "zero_removed": float(cell.median_zero_share),
     "pool_influence": float(cell.pool_influence_share), "influence_removed": float(cell.median_abs_influence_removed),
     "signed_slope_move": float(cell.move_median_signed)},
])
rq1.to_csv(OUT / "rq1_low20_summary.csv", index=False)

rq2 = pd.DataFrame([{
    "dataset": "HarvardX",
    "random_relative_position": float(REL.empirical_percentile.iloc[0]),
    "movement_over_log110": float(REL.movement_over_log110.iloc[0]),
    "altered_log110": float(REL.altered_log110.iloc[0]),
    "altered_log105": float(REL.altered_log105.iloc[0]),
    "altered_log102": float(REL.altered_log102.iloc[0]),
    "n_structured_above_max_random": int(REL.n_structured_above_max_random.iloc[0]),
    "amplification_vs_random_median": float(REL.amplification.iloc[0]),
}])
rq2.to_csv(OUT / "rq2_harvardx_rule_b.csv", index=False)

LOCAL.to_csv(OUT / "rq3_harvardx_local_20.csv", index=False)

pd.DataFrame([{
    "rule": "B",
    "baseline_slope": hx_base,
    "slope_rows": SPOT["pools"]["slope_rows"],
    "low_activity_pool": SPOT["pools"]["rule_B_pool"],
    "unsuccessful_pool": SPOT["pools"]["unsuccessful_persons"],
    "matching_supported_draws_R3_0.01": MATCH["n_inside"],
    "matching_median_abs_residual_exposure": MATCH["median_abs_residual_exposure"],
    "validation_spearman_absolute": VAL["spearman_absolute"],
    "validation_sign_agreement": VAL["sign_agreement"],
}]).to_csv(OUT / "harvardx_rule_b_diagnostics.csv", index=False)

# Hard checks against camera-ready targets
assert abs(hx_base - (-0.8820894953744267)) < 1e-12
assert abs(float(cell.move_median_signed) - 0.00220151826753515) < 1e-12
assert abs(VAL["spearman_absolute"] - 0.9935601512530368) < 1e-12
assert MATCH["n_inside"] == 145
assert int(LOCAL.loc[LOCAL.course.str.contains("CB22x"), "altered"].iloc[0] * 400) == 6
print("wrote", OUT)
print("checks_ok")
