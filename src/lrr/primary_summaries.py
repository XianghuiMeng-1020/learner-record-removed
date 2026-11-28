#!/usr/bin/env python3
"""Summaries, bootstrap, and local results from the primary replicate file."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lrr.primary import findings_for, load_hx, load_kdd, load_oulad, one_estimate  # noqa: E402
from lrr.design import BASE, DS, LOG_GRID, N_BOOT, OUT, PROP_GRID, quintile_pool, seed_for, status_of  # noqa: E402

REP = pd.read_parquet(OUT / "primary_replicates.parquet")


def summarize():
    g = REP.groupby(["dataset", "finding", "scenario", "fraction"], as_index=False)
    rows = []
    for key, sub in REP.groupby(["dataset", "finding", "scenario", "fraction"]):
        st = sub["status"].value_counts(normalize=True)
        rows.append({
            "dataset": key[0], "finding": key[1], "scenario": key[2], "fraction": key[3],
            "n": len(sub),
            "preserved": float(st.get("PRESERVED", 0)),
            "preserved_null": float(st.get("PRESERVED_NULL", 0)),
            "altered": float(st.get("ALTERED", 0)),
            "reversed": float(st.get("REVERSED", 0)),
            "unresolved": float(st.get("UNRESOLVED", 0)),
            "median_abs": float(sub["absolute_movement"].median()),
            "median_signed": float(sub["signed_movement"].median()),
        })
    summ = pd.DataFrame(rows)
    prim = summ[summ.scenario.isin(["R1", "R2", "R3"])]
    amp_rows = []
    for (ds, finding, frac), sub in prim.groupby(["dataset", "finding", "fraction"]):
        r1 = sub[sub.scenario == "R1"]
        if r1.empty:
            continue
        den = float(r1["median_abs"].iloc[0])
        for scen in ("R2", "R3"):
            s = sub[sub.scenario == scen]
            if s.empty:
                continue
            num = float(s["median_abs"].iloc[0])
            amp = num / den if np.isfinite(den) and den > 0 else np.nan
            amp_rows.append({
                "dataset": ds, "finding": finding, "scenario": scen, "fraction": frac,
                "random_abs": den, "structured_abs": num, "amplification": amp,
                "altered": float(s["altered"].iloc[0]),
                "preserved": float(s["preserved"].iloc[0] + s["preserved_null"].iloc[0]),
                "primary_status": (
                    "UNRESOLVED" if s["unresolved"].iloc[0] == 1 else
                    "ALTERED" if s["altered"].iloc[0] >= 0.5 else
                    "REVERSED" if s["reversed"].iloc[0] >= 0.5 else
                    "PRESERVED_NULL" if s["preserved_null"].iloc[0] >= 0.5 else
                    "PRESERVED"
                ),
            })
    amp = pd.DataFrame(amp_rows)
    amp.to_csv(OUT / "amplification_summary.csv", index=False)
    ct_rows = []
    for key, sub in REP.groupby(["dataset", "finding", "scenario", "fraction"]):
        v = sub["critical_tolerance"].dropna().to_numpy()
        if len(v) == 0:
            continue
        ct_rows.append({
            "dataset": key[0], "finding": key[1], "scenario": key[2], "fraction": key[3],
            "n": len(v),
            "p2.5": float(np.percentile(v, 2.5)),
            "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)),
            "p75": float(np.percentile(v, 75)),
            "p97.5": float(np.percentile(v, 97.5)),
        })
    pd.DataFrame(ct_rows).to_csv(OUT / "critical_tolerance_summary.csv", index=False)
    # sensitivity from stored estimates
    sens = []
    for rec in REP.itertuples(index=False):
        kind = "prop" if rec.finding in ("A",) else "contrast"
        grid = PROP_GRID if kind == "prop" else LOG_GRID
        bound0 = 0.02 if rec.finding in ("A", "F3", "HG") else math.log(1.10)
        for b in grid:
            lab = status_of(kind, rec.baseline, rec.estimate, b)
            sens.append((rec.dataset, rec.finding, rec.scenario, rec.fraction, b, lab))
    sdf = pd.DataFrame(sens, columns=["dataset", "finding", "scenario", "fraction", "bound", "status"])
    sdf.to_parquet(OUT / "tolerance_surface.parquet", index=False)
    ss = []
    for key, sub in sdf.groupby(["dataset", "finding", "scenario", "fraction", "bound"]):
        st = sub["status"].value_counts(normalize=True)
        ss.append({
            "dataset": key[0], "finding": key[1], "scenario": key[2], "fraction": key[3], "bound": key[4],
            "preserved": float(st.get("PRESERVED", 0) + st.get("PRESERVED_NULL", 0)),
            "altered": float(st.get("ALTERED", 0)),
            "reversed": float(st.get("REVERSED", 0)),
            "unresolved": float(st.get("UNRESOLVED", 0)),
        })
    pd.DataFrame(ss).to_csv(OUT / "tolerance_surface_summary.csv", index=False)
    summ.to_csv(OUT / "status_summary.csv", index=False)
    return summ, amp


def bootstrap(packs):
    rows = []
    for name, pack in packs.items():
        n = len(pack["ids"])
        rng = np.random.default_rng(BASE + 100000 * DS[name] + 9000)
        for kind, scale, bound in findings_for(name):
            vals = []
            unresolved = 0
            for _ in range(N_BOOT):
                draw = rng.choice(n, size=n, replace=True)
                counts = np.bincount(draw, minlength=n)
                # multiplicity: repeat person contributions
                if kind == "B":
                    reps = counts[pack["cohort_p"]]
                    if reps.sum() < 50:
                        unresolved += 1
                        vals.append(np.nan)
                        continue
                    x = np.repeat(pack["cohort_x"], reps)
                    y = np.repeat(pack["cohort_y"], reps)
                    from lrr.design import sklearn_slope
                    vals.append(sklearn_slope(x, y))
                else:
                    # scale stored sums by counts via a fake keep of expanded persons is wrong.
                    # rebuild by multiplying arrays
                    keep_weight = counts
                    est = weighted_estimate(pack, keep_weight, kind)
                    if not np.isfinite(est):
                        unresolved += 1
                    vals.append(est)
            arr = np.asarray(vals, dtype=float)
            rows.append({
                "dataset": name, "finding": kind,
                "baseline": float(one_estimate(pack, np.ones(n, dtype=bool), kind)),
                "p2.5": float(np.nanpercentile(arr, 2.5)),
                "p97.5": float(np.nanpercentile(arr, 97.5)),
                "valid": int(np.isfinite(arr).sum()),
                "unresolved": unresolved,
            })
            print("BOOT", name, kind, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bootstrap_baseline.csv", index=False)


def weighted_estimate(pack, w, kind):
    def sm(a):
        return float(np.sum(a * w))
    if kind == "A":
        n = sm(pack["nreg"])
        return sm(pack["z"]) / n if n >= 50 else np.nan
    if kind == "F2":
        n = sm(pack["nreg"])
        if n < 50:
            return np.nan
        mu_e = sm(pack["s03"]) / n / 4
        mu_m = sm(pack["s811"]) / n / 4
        return math.log(mu_m / mu_e) if mu_e > 0 and mu_m > 0 else np.nan
    if kind == "F3":
        ny, nn = sm(pack["ny"]), sm(pack["nn"])
        if ny < 50 or nn < 50:
            return np.nan
        return sm(pack["sy"]) / ny - sm(pack["sn"]) / nn
    if kind == "KR":
        n = sm(pack["nreg"])
        if n < 50:
            return np.nan
        mu_e, mu_l = sm(pack["s_early"]) / n, sm(pack["s_late"]) / n
        return math.log(mu_l / mu_e) if mu_e > 0 and mu_l > 0 else np.nan
    if kind == "HG":
        nf, nm = sm(pack["nf"]), sm(pack["nm"])
        if nf < 50 or nm < 50:
            return np.nan
        return sm(pack["sf"]) / nf - sm(pack["sm"]) / nm
    return np.nan


def local_estimates(name, pack, loc, removed):
    """Estimates inside one context, before and after the person deletion."""
    from lrr.design import sklearn_slope
    if name == "OULAD":
        sub = pack["frame"].loc[pack["frame"]["loc"] == loc]
        post = sub.loc[~sub["p"].isin(removed)]
        def est_a(df):
            return np.nan if len(df) < 50 else float((df["early_clicks"] == 0).mean())
        def est_b(df):
            c = df.loc[df["enrolled_day27"]]
            if len(c) < 50:
                return np.nan
            return sklearn_slope(np.log2(1 + c["early_clicks"].to_numpy()), c["y_unsuc"].to_numpy().astype(float))
        return len(sub), len(post), est_a(sub), est_a(post), est_b(sub), est_b(post)
    if name == "KDD":
        sub = pack["enr"].loc[pack["enr"]["course_id"] == loc]
        post = sub.loc[~sub["p"].isin(removed)]
        def est_a(df):
            return np.nan if len(df) < 50 else float((df["a013"] == 0).mean())
        def est_b(df):
            if len(df) < 50:
                return np.nan
            return sklearn_slope(np.log2(1 + df["a013"].to_numpy()), (df["dropout"].to_numpy() == 1).astype(float))
        return len(sub), len(post), est_a(sub), est_a(post), est_b(sub), est_b(post)
    sub = pack["df"].loc[pack["df"]["course_id"] == loc]
    post = sub.loc[~sub["p"].isin(removed)]
    def hx_a(df):
        return np.nan if len(df) < 50 else float((df["viewed"] == "0").mean())
    def hx_b(df):
        nev = pd.to_numeric(df["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce")
        use = ~((df["viewed"] == "1").to_numpy() & ~np.isfinite(nev.to_numpy()))
        d = df.loc[use]
        if len(d) < 50:
            return np.nan
        nev2 = pd.to_numeric(d["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce").to_numpy()
        nev2 = np.where(d["viewed"].to_numpy() == "0", 0.0, nev2)
        y = (d["certified"].to_numpy() == "0").astype(float)
        return sklearn_slope(np.log2(1 + nev2), y)
    return len(sub), len(post), hx_a(sub), hx_a(post), hx_b(sub), hx_b(post)


def local(packs):
    rows = []
    for name, pack in packs.items():
        n = len(pack["ids"])
        pool = quintile_pool(np.arange(n), pack["act"])
        n_req = int(round(0.20 * n))
        take = min(n_req, len(pool))
        rng = np.random.default_rng(seed_for(name, "R2", 0.20, 0))
        removed = set(rng.choice(pool, size=take, replace=False).tolist())
        specs = {"A": ("prop", 0.02), "B": ("contrast", math.log(1.10))}
        contexts = pd.unique(pack["locs"])
        for loc in contexts:
            base_n, post_n, a0, a1, b0, b1 = local_estimates(name, pack, loc, removed)
            for kind, e0, er in (("A", a0, a1), ("B", b0, b1)):
                scale, bound = specs[kind]
                if base_n < 50:
                    lab, reason = "UNRESOLVED", "n<50"
                else:
                    lab, reason = status_of(scale, e0, er, bound), ""
                rows.append({
                    "dataset": name, "context": str(loc), "finding": kind,
                    "baseline_n": base_n, "post_n": post_n,
                    "baseline": e0, "estimate": er,
                    "movement": (er - e0) if np.isfinite(e0) and np.isfinite(er) else np.nan,
                    "status": lab, "reason": reason,
                })
        print("LOCAL", name, len(contexts), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "local_results.csv", index=False)


if __name__ == "__main__":
    print("SUM", flush=True)
    summarize()
    print("LOAD", flush=True)
    packs = {"OULAD": load_oulad(), "KDD": load_kdd(), "HX": load_hx()}
    bootstrap(packs)
    local(packs)
    print("POST_DONE", flush=True)
