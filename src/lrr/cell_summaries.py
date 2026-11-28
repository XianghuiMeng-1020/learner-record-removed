#!/usr/bin/env python3
"""Cell-level summaries, exposure-unusualness, tolerance surface, and nested-path crossings.

Reads the primary replicate file. Draws no new deletions.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lrr.paths import DEPTH as OUT, PRIMARY as SRC  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)

LOG110 = math.log(1.10)
PROP_GRID = [0.005, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]
LOG_GRID = [math.log(x) for x in (1.02, 1.05, 1.10, 1.15, 1.20, 1.25)]
PROP_FINDINGS = {"A"}
# F3 and HG use the proportion bound but the contrast label rule.
CONTRAST_PROP_BOUND = {"F3", "HG"}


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


def primary_bound(finding):
    if finding in ("A", "F3", "HG"):
        return 0.02
    return LOG110


def label_one(finding, e0, er, bound):
    if finding in PROP_FINDINGS:
        return prop_label(e0, er, bound)
    return contrast_label(e0, er, bound)


def majority_label(counts):
    """Mode of replicate labels. Ties are reported as TIE rather than forced."""
    if not counts:
        return "UNRESOLVED"
    best = max(counts.values())
    winners = sorted([k for k, v in counts.items() if v == best])
    if len(winners) > 1:
        return "TIE:" + "+".join(winners)
    return winners[0]


def q(arr, p):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    return float(np.percentile(arr, p, method="linear"))


def cell_summary(rep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset", "finding", "scenario", "fraction"]
    for key, sub in rep.groupby(group_cols, sort=True):
        signed = sub["signed_movement"].to_numpy(dtype=float)
        absolute = sub["absolute_movement"].to_numpy(dtype=float)
        status = sub["status"].astype(str)
        counts = status.value_counts().to_dict()
        n = len(sub)
        altered_n = int(counts.get("ALTERED", 0))
        reversed_n = int(counts.get("REVERSED", 0))
        unresolved_n = int(counts.get("UNRESOLVED", 0))
        finite = np.isfinite(absolute)
        med_est = float(np.nanmedian(sub["estimate"].to_numpy(dtype=float)))
        base = float(sub["baseline"].iloc[0])
        bound = primary_bound(key[1])
        med_label = label_one(key[1], base, med_est, bound)
        maj = majority_label(counts)
        med_abs = float(np.nanmedian(absolute))
        rows.append({
            "dataset": key[0],
            "finding": key[1],
            "scenario": key[2],
            "fraction": key[3],
            "n_replicates": n,
            "median_signed": float(np.nanmedian(signed)),
            "median_abs": med_abs,
            "mean_abs": float(np.nanmean(absolute)),
            "q05_abs": q(absolute, 5),
            "q25_abs": q(absolute, 25),
            "q75_abs": q(absolute, 75),
            "q95_abs": q(absolute, 95),
            "alteration_count": altered_n,
            "alteration_frequency": altered_n / n,
            "reversal_count": reversed_n,
            "reversal_frequency": reversed_n / n,
            "unresolved_count": unresolved_n,
            "unresolved_frequency": unresolved_n / n,
            "material_count": altered_n + reversed_n,
            "material_frequency": (altered_n + reversed_n) / n,
            "majority_label": maj,
            "median_estimate": med_est,
            "median_estimate_label": med_label,
            "median_abs_exceeds_primary_bound": bool(med_abs > bound) if np.isfinite(med_abs) else False,
            "majority_vs_median_label": "AGREE" if maj == med_label else "DIVERGE",
            "primary_bound": bound,
            "mc_se_alteration": math.sqrt((altered_n / n) * (1 - altered_n / n) / n),
        })
    return pd.DataFrame(rows)


def unusualness(rep: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    structured = cells[cells.scenario.isin(["R2", "R3"])]
    for rec in structured.itertuples(index=False):
        rnd = rep[
            (rep.dataset == rec.dataset)
            & (rep.finding == rec.finding)
            & (rep.scenario == "R1")
            & (np.isclose(rep.fraction, rec.fraction))
        ]
        rabs = rnd["absolute_movement"].to_numpy(dtype=float)
        rabs = rabs[np.isfinite(rabs)]
        s_med = rec.median_abs
        n_r = len(rabs)
        if n_r == 0 or not np.isfinite(s_med):
            continue
        n_less = int(np.sum(rabs < s_med))
        n_tie = int(np.sum(rabs == s_med))
        n_ge = int(np.sum(rabs >= s_med))
        percentile = 100.0 * (n_less + 0.5 * n_tie) / n_r
        tail = n_ge / n_r
        r_med = float(np.median(rabs))
        amp = s_med / r_med if r_med > 0 else np.nan
        bound = rec.primary_bound
        y = s_med / bound if bound > 0 else np.nan
        unusual = bool(percentile >= 95.0)
        outside = bool(s_med > bound)
        if unusual and outside:
            quadrant = "UNUSUAL_OUTSIDE"
        elif unusual and not outside:
            quadrant = "UNUSUAL_INSIDE"
        elif (not unusual) and outside:
            quadrant = "ORDINARY_OUTSIDE"
        else:
            quadrant = "ORDINARY_INSIDE"
        # below-random is ordinary on this percentile rule and is flagged separately
        below_random = bool(s_med < r_med)
        rows.append({
            "dataset": rec.dataset,
            "finding": rec.finding,
            "scenario": rec.scenario,
            "fraction": rec.fraction,
            "structured_median_abs": s_med,
            "random_median_abs": r_med,
            "amplification": amp,
            "empirical_percentile": percentile,
            "tail_proportion_random_ge_structured_median": tail,
            "movement_over_bound": y,
            "primary_bound": bound,
            "majority_label": rec.majority_label,
            "median_estimate_label": rec.median_estimate_label,
            "quadrant": quadrant,
            "below_random_median": below_random,
            "n_random": n_r,
        })
    return pd.DataFrame(rows)


def tolerance_surface(rep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, sub in rep.groupby(["dataset", "finding", "scenario", "fraction"], sort=True):
        finding = key[1]
        grid = PROP_GRID if finding in ("A", "F3", "HG") else LOG_GRID
        base = sub["baseline"].to_numpy(dtype=float)
        est = sub["estimate"].to_numpy(dtype=float)
        signed = sub["signed_movement"].to_numpy(dtype=float)
        n = len(sub)
        for b in grid:
            labels = [label_one(finding, b0, er, b) for b0, er in zip(base, est)]
            vc = pd.Series(labels).value_counts()
            rows.append({
                "dataset": key[0],
                "finding": finding,
                "scenario": key[2],
                "fraction": key[3],
                "tolerance": b,
                "n": n,
                "alteration_frequency": float(vc.get("ALTERED", 0) / n),
                "reversal_frequency": float(vc.get("REVERSED", 0) / n),
                "unresolved_frequency": float(vc.get("UNRESOLVED", 0) / n),
                "preserved_frequency": float((vc.get("PRESERVED", 0) + vc.get("PRESERVED_NULL", 0)) / n),
                "median_signed": float(np.nanmedian(signed)),
                "median_abs": float(np.nanmedian(np.abs(signed))),
            })
    return pd.DataFrame(rows)


def first_crossing(rep: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coarse f* on the stored nested R4 paths only. Fractions are 1/2/5/10/20%."""
    r4 = rep[rep.scenario == "R4"].copy()
    order = [0.01, 0.02, 0.05, 0.10, 0.20]
    paths = []
    for key, sub in r4.groupby(["dataset", "finding", "replicate"], sort=True):
        sub = sub.set_index("fraction")
        hit = np.nan
        for f in order:
            row = sub.loc[f]
            if row["status"] in ("ALTERED", "REVERSED"):
                hit = f
                break
        paths.append({
            "dataset": key[0],
            "finding": key[1],
            "path": int(key[2]),
            "first_crossing_fraction": hit,
            "censored_beyond_0.20": not np.isfinite(hit),
            "design": "R4_nested_random_coarse_grid",
        })
    path_df = pd.DataFrame(paths)
    summary = []
    for key, sub in path_df.groupby(["dataset", "finding"], sort=True):
        cens = sub["censored_beyond_0.20"]
        crossed = sub.loc[~cens, "first_crossing_fraction"]
        summary.append({
            "dataset": key[0],
            "finding": key[1],
            "n_paths": len(sub),
            "n_crossed_by_0.20": int((~cens).sum()),
            "proportion_censored": float(cens.mean()),
            "median_fstar_among_crossers": float(crossed.median()) if len(crossed) else np.nan,
            "design": "R4_nested_random_coarse_grid",
            "note": "Not a 1% grid. Structured scenarios are not nested and are excluded.",
        })
    return path_df, pd.DataFrame(summary)


def main():
    rep = pd.read_parquet(SRC / "primary_replicates.parquet")
    cells = cell_summary(rep)
    cells.to_csv(OUT / "cell_level_summary.csv", index=False)
    uns = unusualness(rep, cells)
    uns.to_csv(OUT / "unusualness_materiality.csv", index=False)
    tol = tolerance_surface(rep)
    tol.to_csv(OUT / "tolerance_surface.csv", index=False)
    paths, fsum = first_crossing(rep)
    paths.to_csv(OUT / "fragility_paths.csv", index=False)
    fsum.to_csv(OUT / "first_crossing_summary.csv", index=False)
    diverge = cells[cells.majority_vs_median_label != "AGREE"]
    diverge.to_csv(OUT / "majority_median_divergences.csv", index=False)
    print("CELLS", len(cells))
    print("DIVERGE", len(diverge))
    print("R4_FIRST_CROSS")
    print(fsum.to_string(index=False))


if __name__ == "__main__":
    main()
