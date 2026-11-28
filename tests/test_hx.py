import numpy as np
import pandas as pd

from lrr import hx


def frame():
    return (
        pd.Series(["0", "0", "1", "1", "0"]),
        pd.Series(["", "7", "", "3", "NA"]),
    )


def test_default_rule_is_b():
    assert hx.RULE == "B"


def test_missing_count_with_viewed0_becomes_zero():
    viewed, nev = frame()
    counts, _ = hx.event_counts(viewed, nev, rule="B")
    assert counts[0] == 0.0 and counts[4] == 0.0


def test_positive_count_with_viewed0_is_preserved():
    viewed, nev = frame()
    counts, _ = hx.event_counts(viewed, nev, rule="B")
    assert counts[1] == 7.0
    counts_a, _ = hx.event_counts(viewed, nev, rule="A")
    assert counts_a[1] == 0.0


def test_missing_count_with_viewed1_is_excluded_from_slope():
    viewed, nev = frame()
    counts, use = hx.event_counts(viewed, nev, rule="B")
    assert use.tolist() == [True, True, False, True, True]
    assert np.isnan(counts[2])
    assert counts[3] == 3.0
