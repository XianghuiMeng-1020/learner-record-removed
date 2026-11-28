#!/usr/bin/env python3
"""Persistence frontier metrics computed from the primary replicate file."""
from __future__ import annotations


import numpy as np
import pandas as pd

from lrr.paths import FRONTIER as OUT, PRIMARY as EXT  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
from lrr.design import LOG110, LOG_GRID  # noqa: E402

BOUND = {
    "A": 0.02, "F3": 0.02, "HG": 0.02,
    "B": LOG110, "F2": LOG110, "KR": LOG110,
}
FRACS = [0.01, 0.02, 0.05, 0.10, 0.20]


def classify(excess, ss, q95_hit):
    if excess < 0:
        return "STRUCTURED BELOW RANDOM"
    if excess > 0 and q95_hit and ss >= 0.95:
        return "STRUCTURED CLEARLY ABOVE RANDOM"
    if excess > 0:
        return "STRUCTURED MODESTLY ABOVE RANDOM"
    return "SIMILAR DISTRIBUTIONS"


def frontier_shape(meds):
    m = np.asarray(meds, dtype=float)
    diffs = np.diff(m)
    if np.all(diffs >= -1e-9):
        return "FLAT_NEAR_ZERO" if (m[-1] - m[0]) < 1e-4 else "MONOTONIC_INCREASING"
    if m[-1] >= np.max(m) - 1e-9:
        return "APPROXIMATELY_INCREASING"
    return "NONMONOTONIC"


def majority_status(s):
    return s.value_counts().index[0]


def main():
    rep = pd.read_parquet(EXT / "primary_replicates.parquet")
    rep = rep[rep.scenario.isin(["R1", "R2", "R3"])].copy()
    rows = []
    for (ds, finding, frac), g in rep.groupby(["dataset", "finding", "fraction"]):
        r = g.loc[g.scenario == "R1", "absolute_movement"].to_numpy()
        if len(r) == 0:
            continue
        q95 = float(np.quantile(r, 0.95))
        for scen in ("R2", "R3"):
            s = g.loc[g.scenario == scen, "absolute_movement"].to_numpy()
            if len(s) == 0:
                continue
            med_s, med_r = float(np.median(s)), float(np.median(r))
            gt = np.sum(s[:, None] > r[None, :])
            eq = np.sum(s[:, None] == r[None, :])
            ss = (gt + 0.5 * eq) / (len(s) * len(r))
            below = np.sum(r < med_s)
            ties = np.sum(r == med_s)
            pct = 100.0 * (below + 0.5 * ties) / len(r)
            hit = bool(med_s > q95)
            st = g.loc[g.scenario == scen, "status"]
            rows.append({
                "dataset": ds, "finding": finding, "scenario": scen, "fraction": frac,
                "structured_median": med_s, "random_median": med_r,
                "median_excess": med_s - med_r,
                "amplification": med_s / med_r if med_r > 0 else np.nan,
                "stochastic_superiority": ss,
                "random_percentile": pct,
                "random_q95": q95,
                "q95_exceedance": hit,
                "rank_overlap": 1 - abs(2 * ss - 1),
                "interpretation": classify(med_s - med_r, ss, hit),
                "primary_status": majority_status(st),
            })
    dist = pd.DataFrame(rows).sort_values(["dataset", "finding", "scenario", "fraction"])
    dist.to_csv(OUT / "structured_random_distributional.csv", index=False)

    front_rows = []
    shape_rows = []
    for (ds, finding, scen), g in rep.groupby(["dataset", "finding", "scenario"]):
        bound = BOUND[finding]
        meds = []
        for frac in FRACS:
            x = g.loc[np.isclose(g.fraction, frac), "critical_tolerance"].dropna().to_numpy()
            qs = np.nanpercentile(x, [2.5, 25, 50, 75, 97.5]) if len(x) else [np.nan] * 5
            meds.append(qs[2])
            front_rows.append({
                "dataset": ds, "finding": finding, "scenario": scen, "fraction": frac,
                "n": len(x), "ct_p2.5": qs[0], "ct_p25": qs[1], "ct_median": qs[2],
                "ct_p75": qs[3], "ct_p97.5": qs[4],
                "primary_bound": bound,
                "frontier_margin": qs[2] / bound if bound else np.nan,
            })
        shape = frontier_shape(meds)
        crossed = [f for f, m in zip(FRACS, meds) if np.isfinite(m) and m > bound]
        first = crossed[0] if crossed else ">20% / not observed"
        grid = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05] if bound == 0.02 else list(LOG_GRID)
        wider = None
        persists_wide = False
        if crossed:
            mfirst = meds[FRACS.index(crossed[0])]
            above = [b for b in grid if b > bound and mfirst <= b]
            wider = above[0] if above else "persists past widest nearby"
            persists_wide = bool(meds[-1] > max(grid))
        shape_rows.append({
            "dataset": ds, "finding": finding, "scenario": scen, "shape": shape,
            "first_median_crossing": first, "nearby_wider_bound_that_contains_first": wider,
            "persists_through_widest": persists_wide,
            **{f"m{int(f*100)}": m for f, m in zip(FRACS, meds)},
        })
    front = pd.DataFrame(front_rows)
    front.to_csv(OUT / "persistence_frontier.csv", index=False)
    front.to_csv(OUT / "persistence_frontier_figure_data.csv", index=False)
    pd.DataFrame(shape_rows).to_csv(OUT / "persistence_frontier_shape.csv", index=False)

    # scenario heterogeneity from the same medians
    het = front[front.scenario.isin(["R2", "R3"])][
        ["dataset", "finding", "scenario", "fraction", "ct_median", "primary_bound", "frontier_margin"]
    ].copy()
    het = het.rename(columns={"ct_median": "median_abs", "frontier_margin": "normalized_movement"})
    wide = het.pivot_table(index=["dataset", "finding", "fraction"], columns="scenario", values="normalized_movement")
    wide = wide.reset_index()
    wide["r2_minus_r3"] = wide["R2"] - wide["R3"]
    wide["larger"] = np.where(wide["R2"] > wide["R3"], "R2", np.where(wide["R3"] > wide["R2"], "R3", "TIE"))
    status = rep.groupby(["dataset", "finding", "scenario", "fraction"])["status"].agg(majority_status).reset_index()
    wide = wide.merge(status[status.scenario == "R2"][["dataset", "finding", "fraction", "status"]].rename(columns={"status": "status_r2"}),
                      on=["dataset", "finding", "fraction"])
    wide = wide.merge(status[status.scenario == "R3"][["dataset", "finding", "fraction", "status"]].rename(columns={"status": "status_r3"}),
                      on=["dataset", "finding", "fraction"])
    wide.to_csv(OUT / "scenario_heterogeneity.csv", index=False)

    # landscape: one row per dataset x finding x scenario x fraction
    land = front.merge(
        dist[["dataset", "finding", "scenario", "fraction", "stochastic_superiority", "random_percentile", "interpretation", "amplification"]],
        on=["dataset", "finding", "scenario", "fraction"], how="left",
    )
    land = land.merge(status, on=["dataset", "finding", "scenario", "fraction"], how="left")
    # grain note: pooled engagement rows, and the local crossing count for the pooled slope cell
    # (20 % low-activity deletion), taken from local_divergence_depth.csv (run local_depth first)
    local = pd.read_csv(OUT / "local_divergence_depth.csv")
    crossed = local.groupby("dataset")["primary_status"].agg(lambda s: f"local {int((s == 'ALTERED').sum())}/{len(s)} crossed")
    land["local_grain"] = np.nan
    land.loc[land["finding"] == "A", "local_grain"] = "pooled already altered where median margin>1; local not an RQ3 test"
    focal = (land["finding"] == "B") & (land["scenario"] == "R2") & np.isclose(land["fraction"], 0.20)
    land.loc[focal, "local_grain"] = land.loc[focal, "dataset"].map(crossed)
    land.to_csv(OUT / "persistence_landscape_matrix.csv", index=False)
    print("DIST", len(dist), "FRONT", len(front), "HET", len(wide))
    # key lines
    key = dist[(dist.scenario == "R2") & np.isclose(dist.fraction, 0.2) & dist.finding.isin(["A", "B"])]
    print(key[["dataset", "finding", "amplification", "stochastic_superiority", "random_percentile", "q95_exceedance", "interpretation", "primary_status"]].to_string(index=False))
    print("--- shapes nonmonotonic ---")
    sh = pd.DataFrame(shape_rows)
    print(sh.loc[sh["shape"] != "MONOTONIC_INCREASING", ["dataset", "finding", "scenario", "shape", "first_median_crossing"]].to_string(index=False))
    print("--- first crossings A/B R2 ---")
    print(sh.loc[(sh.scenario == "R2") & sh.finding.isin(["A", "B"]), ["dataset", "finding", "shape", "first_median_crossing", "persists_through_widest"]].to_string(index=False))


if __name__ == "__main__":
    main()
