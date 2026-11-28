#!/usr/bin/env python3
"""Local-divergence diagnostics for each dataset-specific context. No new deletion."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lrr.paths import FRONTIER as OUT, PRIMARY  # noqa: E402
from lrr.primary import load_oulad, load_kdd, load_hx  # noqa: E402
from lrr.design import LOG_GRID, LOG110, quintile_pool  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
LOC = pd.read_csv(PRIMARY / "local_results.csv")


def b_rows(name, pack, loc):
    if name == "OULAD":
        sub = pack["frame"].loc[pack["frame"]["loc"] == loc]
        c = sub.loc[sub["enrolled_day27"]]
        return c["p"].to_numpy(), c["y_unsuc"].to_numpy().astype(float)
    if name == "KDD":
        sub = pack["enr"].loc[pack["enr"]["course_id"] == loc]
        return sub["p"].to_numpy(), (sub["dropout"].to_numpy() == 1).astype(float)
    sub = pack["df"].loc[pack["df"]["course_id"] == loc]
    nev = pd.to_numeric(sub["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce")
    use = ~((sub["viewed"] == "1").to_numpy() & ~np.isfinite(nev.to_numpy()))
    d = sub.loc[use]
    return d["p"].to_numpy(), (d["certified"].to_numpy() == "0").astype(float)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main():
    print("LOAD", flush=True)
    packs = {"OULAD": load_oulad(), "KDD": load_kdd(), "HX": load_hx()}
    rows = []
    b = LOC[LOC.finding == "B"].copy()
    for name, pack in packs.items():
        n = len(pack["ids"])
        pool = set(quintile_pool(np.arange(n), pack["act"]).tolist())
        sub = b[b.dataset == name]
        for rec in sub.itertuples(index=False):
            persons, y = b_rows(name, pack, rec.context)
            if len(persons) == 0:
                share = prev = np.nan
                n_el = 0
            else:
                share = float(np.mean([int(p) in pool for p in persons]))
                prev = float(np.mean(y))
                n_el = int(len(persons))
            move = rec.movement
            abs_m = abs(move) if np.isfinite(move) else np.nan
            rows.append({
                "dataset": name, "context": rec.context,
                "eligible_n": n_el, "frozen_context_n": rec.baseline_n,
                "baseline": rec.baseline,
                "low_activity_pool_share": share,
                "unsuccessful_prevalence": prev,
                "absolute_movement": abs_m,
                "primary_bound": LOG110,
                "normalized_movement": abs_m / LOG110 if np.isfinite(abs_m) else np.nan,
                "crossing_margin": abs_m - LOG110 if np.isfinite(abs_m) else np.nan,
                "primary_status": rec.status,
            })
    depth = pd.DataFrame(rows)
    depth.to_csv(OUT / "local_divergence_depth.csv", index=False)

    surf = []
    for name, g in depth.groupby("dataset"):
        for bound in LOG_GRID:
            finite = g["absolute_movement"].notna()
            crossed = finite & (g["absolute_movement"] > bound)
            inside = finite & (g["absolute_movement"] <= bound)
            unresolved = ~finite
            surf.append({
                "dataset": name, "bound": bound, "factor": round(math.exp(bound), 2),
                "n_contexts": len(g), "inside": int(inside.sum()),
                "crossed": int(crossed.sum()), "unresolved": int(unresolved.sum()),
            })
    pd.DataFrame(surf).to_csv(OUT / "local_tolerance_surface.csv", index=False)

    predictors = [
        "eligible_n", "baseline", "low_activity_pool_share", "unsuccessful_prevalence",
    ]
    assoc = []
    raw = []
    for di, name in enumerate(("OULAD", "KDD")):
        g = depth[depth.dataset == name].dropna(subset=["normalized_movement"] + predictors)
        y = g["normalized_movement"].to_numpy()
        rng_b = np.random.default_rng(20260925 + 12000 + di)
        rng_p = np.random.default_rng(20260925 + 12000 + di + 1000)
        for pred in predictors:
            x = g[pred].to_numpy()
            rho, p = spearmanr(x, y)
            boots = []
            n = len(y)
            for _ in range(2000):
                ix = rng_b.integers(0, n, n)
                if np.unique(x[ix]).size < 2 or np.unique(y[ix]).size < 2:
                    continue
                boots.append(spearmanr(x[ix], y[ix]).statistic)
            boots = np.asarray(boots)
            perm = []
            for _ in range(2000):
                xp = rng_p.permutation(x)
                perm.append(spearmanr(xp, y).statistic)
            perm = np.asarray(perm)
            p_perm = (np.sum(np.abs(perm) >= abs(rho)) + 1) / (len(perm) + 1)
            raw.append((name, pred, rho, p, p_perm, np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5), n))
    holm_p = holm([r[4] for r in raw])
    for r, hp in zip(raw, holm_p):
        assoc.append({
            "dataset": r[0], "predictor": r[1], "n": r[7], "spearman_rho": r[2],
            "raw_scipy_p": r[3], "permutation_p": r[4], "holm_p": hp,
            "boot_p2.5": r[5], "boot_p97.5": r[6],
        })
    # HarvardX descriptive only
    g = depth[depth.dataset == "HX"].dropna(subset=["normalized_movement"] + predictors)
    for pred in predictors:
        rho, _ = spearmanr(g[pred], g["normalized_movement"])
        assoc.append({
            "dataset": "HX", "predictor": pred, "n": len(g), "spearman_rho": rho,
            "raw_scipy_p": np.nan, "permutation_p": np.nan, "holm_p": np.nan,
            "boot_p2.5": np.nan, "boot_p97.5": np.nan,
        })
    pd.DataFrame(assoc).to_csv(OUT / "local_diagnostic_associations.csv", index=False)

    contrasts = []
    for name in ("OULAD", "KDD"):
        g = depth[depth.dataset == name]
        for pred in predictors:
            for label, mask in (("crossed", g.primary_status == "ALTERED"), ("not_crossed", g.primary_status != "ALTERED")):
                x = g.loc[mask, pred].dropna()
                contrasts.append({
                    "dataset": name, "predictor": pred, "group": label, "n": len(x),
                    "median": float(x.median()) if len(x) else np.nan,
                    "q25": float(x.quantile(0.25)) if len(x) else np.nan,
                    "q75": float(x.quantile(0.75)) if len(x) else np.nan,
                })
    pd.DataFrame(contrasts).to_csv(OUT / "local_crossing_contrasts.csv", index=False)
    print(pd.DataFrame(assoc).to_string(index=False))
    print(pd.DataFrame(surf).to_string(index=False))
    print(depth.groupby("dataset")[["absolute_movement", "normalized_movement", "crossing_margin"]].describe())


if __name__ == "__main__":
    main()
