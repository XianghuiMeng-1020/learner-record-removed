#!/usr/bin/env python3
"""Study design: constants, seeds, status classification, and exact estimators."""

from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression

from lrr.paths import DATA, PRIMARY as OUT, RAW_OULAD  # noqa: E402,F401

OUT.mkdir(parents=True, exist_ok=True)

LOG110 = math.log(1.10)
FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20]
N_REP = 400
N_PATH = 100
N_BOOT = 1000
BASE = 20260925
PROP_GRID = [0.005, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]
LOG_GRID = [math.log(x) for x in (1.02, 1.05, 1.10, 1.15, 1.20, 1.25)]
SCEN = {"R1": 0, "R2": 1, "R3": 2, "R4": 3}
DS = {"OULAD": 0, "KDD": 1, "HX": 2}


def contrast_label(e0, er, bound):
    if not np.isfinite(e0) or not np.isfinite(er):
        return "UNRESOLVED"
    a0, ar = abs(e0), abs(er)
    if a0 <= bound and ar <= bound:
        return "PRESERVED_NULL"
    if a0 <= bound or ar <= bound:
        return "ALTERED"
    if np.sign(e0) != np.sign(er):
        return "REVERSED"
    if abs(er - e0) <= bound:
        return "PRESERVED"
    return "ALTERED"


def prop_label(p0, pr, bound=0.02):
    if not np.isfinite(pr):
        return "UNRESOLVED"
    return "PRESERVED" if abs(pr - p0) <= bound else "ALTERED"


def logit_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) < 50 or np.unique(y).size < 2:
        return np.nan
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2)
    for _ in range(30):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        z = eta + (y - p) / w
        A = X.T @ (X * w[:, None])
        b = X.T @ (w * z)
        try:
            nxt = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return np.nan
        if np.max(np.abs(nxt - beta)) < 1e-12:
            beta = nxt
            break
        beta = nxt
    return float(beta[1])


_CLF = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)


def sklearn_slope(x, y):
    y = np.asarray(y)
    if len(y) < 50 or np.unique(y).size < 2:
        return np.nan
    _CLF.fit(np.asarray(x, dtype=float).reshape(-1, 1), y)
    return float(_CLF.coef_.ravel()[0])


def seed_for(ds, scen, frac, rep):
    return BASE + 100000 * DS[ds] + 1000 * SCEN[scen] + 10 * FRACTIONS.index(frac) + rep


def quintile_pool(ids, activity):
    activity = np.asarray(activity, dtype=float)
    ids = np.asarray(ids)
    ok = np.isfinite(activity)
    ids, activity = ids[ok], activity[ok]
    order = np.argsort(activity, kind="mergesort")
    k = int(round(0.2 * len(ids)))
    k = max(k, 1)
    cutoff = activity[order[k - 1]]
    return ids[activity <= cutoff]


def status_of(kind, e0, er, bound):
    if kind == "prop":
        return prop_label(e0, er, bound)
    return contrast_label(e0, er, bound)


def crit_tol(e0, er, label):
    if label in ("UNRESOLVED", "REVERSED") or not np.isfinite(er):
        return np.nan
    return float(abs(er - e0))
