"""Unit tests for the status classification, seeds, pools, and estimators."""

import math

import numpy as np

from lrr.design import (
    BASE,
    DS,
    FRACTIONS,
    LOG110,
    contrast_label,
    crit_tol,
    prop_label,
    quintile_pool,
    seed_for,
    sklearn_slope,
    status_of,
)


def test_constants():
    assert FRACTIONS == [0.01, 0.02, 0.05, 0.10, 0.20]
    assert math.isclose(LOG110, math.log(1.10))
    assert BASE == 20260925


def test_proportion_label_boundary_is_inclusive():
    assert prop_label(0.25, 0.75, 0.5) == "PRESERVED"          # |difference| equals the bound exactly
    assert prop_label(0.25, float(np.nextafter(0.75, 1.0)), 0.5) == "ALTERED"
    assert prop_label(0.50, float("nan"), 0.02) == "UNRESOLVED"


def test_contrast_label_order():
    b = LOG110
    assert contrast_label(float("nan"), 0.1, b) == "UNRESOLVED"
    assert contrast_label(0.01, 0.02, b) == "PRESERVED_NULL"
    assert contrast_label(0.01, 0.50, b) == "ALTERED"          # exactly one estimate inside the bound
    assert contrast_label(0.50, 0.01, b) == "ALTERED"
    assert contrast_label(-0.50, 0.40, b) == "REVERSED"
    assert contrast_label(-0.50, -0.55, b) == "PRESERVED"
    assert contrast_label(-0.50, -0.50 - 2 * b, b) == "ALTERED"
    assert contrast_label(b, b, b) == "PRESERVED_NULL"           # bound is inclusive


def test_critical_tolerance_defined_only_for_resolved_non_reversed():
    assert math.isnan(crit_tol(0.1, 0.2, "UNRESOLVED"))
    assert math.isnan(crit_tol(0.1, -0.2, "REVERSED"))
    assert math.isclose(crit_tol(0.1, 0.25, "ALTERED"), 0.15)
    assert status_of("prop", 0.5, 0.51, 0.02) == "PRESERVED"


def test_seeds_are_distinct_and_deterministic():
    seen = set()
    for ds in DS:
        for scen in ("R1", "R2", "R3"):
            for frac in FRACTIONS:
                for rep in (0, 399):
                    s = seed_for(ds, scen, frac, rep)
                    assert s == seed_for(ds, scen, frac, rep)
                    seen.add(s)
    assert len(seen) == 3 * 3 * 5 * 2


def test_quintile_pool_is_tie_inclusive():
    activity = np.array([0, 0, 0, 0, 0, 0, 5, 6, 7, 8], dtype=float)
    pool = quintile_pool(np.arange(10), activity)
    assert set(pool.tolist()) == {0, 1, 2, 3, 4, 5}


def test_unpenalized_slope_matches_known_sign():
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    y = (rng.uniform(size=4000) < 1 / (1 + np.exp(-(0.3 - 0.8 * x)))).astype(float)
    assert -1.0 < sklearn_slope(x, y) < -0.6
    assert math.isnan(sklearn_slope(x[:20], y[:20]))
