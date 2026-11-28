#!/usr/bin/env python3
"""Finish the post hoc grid, the random-exposure bank, and exposure matching.

Checkpoints one dataset at a time.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from lrr import mechanism as mc  # noqa: E402
from lrr.design import prop_label, sklearn_slope  # noqa: E402
from lrr.paths import DEPTH  # noqa: E402

DER, RES, DIAG = mc.DER, mc.RES, mc.DIAG
LOADERS = {"OULAD": mc.load_oulad, "KDD": mc.load_kdd, "HX": mc.load_hx}
EXTRA_SLOPE = 1600  # plus the frozen 400 = 2000 exact-slope random candidates
EXPOSURE_ONLY_EXTRA = 0  # slope bank already covers 2000; no separate exposure-only set


def one_dataset(name):
    slope_path = DER / f"random_bank_{name}.parquet"
    post_path = DER / f"posthoc_{name}.parquet"
    if slope_path.exists() and post_path.exists():
        print(name, "CHECKPOINT_HIT", flush=True)
        return
    t0 = time.perf_counter()
    print(name, "LOAD", flush=True)
    pack = LOADERS[name]()
    arrs = mc.person_arrays(name, pack)
    tot = mc.totals(arrs)
    n = len(pack["ids"])
    pools = {
        "R1": np.arange(n),
        "R2": mc.quintile_pool(np.arange(n), pack["act"]),
        "R3": np.flatnonzero(pack["unsuc"]),
    }
    x = np.asarray(pack["cohort_x"], dtype=float)
    y = np.asarray(pack["cohort_y"], dtype=float)
    person = np.asarray(pack["cohort_p"])
    base_b = sklearn_slope(x, y)
    z_tot = float(arrs["zero"].sum())
    n_rows = float(arrs["nreg"].sum())
    base_a = z_tot / n_rows
    infl = pd.read_parquet(DEPTH / f"person_influence_{name}.parquet")
    infl = infl.sort_values("person").influence_B.to_numpy()
    total_abs = float(np.nansum(np.abs(infl)))
    bank_rows = []
    for frac in mc.FRACTIONS:
        n_req = int(round(frac * n))
        for rep in range(400, 400 + EXTRA_SLOPE):
            rng = np.random.default_rng(mc.seed_bank(name, frac, rep))
            removed = rng.choice(n, size=n_req, replace=False)
            got = mc.exposure_for_removed(arrs, removed, tot)
            keep = np.ones(n, dtype=bool)
            keep[removed] = False
            est = sklearn_slope(x[keep[person]], y[keep[person]])
            vals = infl[removed]
            fin = vals[np.isfinite(vals)]
            bank_rows.append({
                "dataset": name, "fraction": frac, "replicate": rep, "source": "posthoc_bank",
                "row_share_deleted": got["row_fraction"],
                "activity_share_deleted": got["activity_fraction"],
                "unsuccessful_share_deleted": got["unsuc_fraction"],
                "zero_engagement_share_deleted": got["zero_fraction"],
                "signed_movement": est - base_b if np.isfinite(est) else np.nan,
                "sum_signed_influence": float(fin.sum()) if len(fin) else np.nan,
                "abs_influence_share": float(np.abs(fin).sum()) / total_abs if len(fin) and total_abs else np.nan,
            })
        print(name, "BANK", frac, flush=True)
    pd.DataFrame(bank_rows).to_parquet(slope_path, index=False)
    post_rows = []
    for scen, pool in pools.items():
        for frac in mc.POSTHOC_FRACTIONS:
            n_req = int(round(frac * n))
            take = min(n_req, len(pool))
            for rep in range(400):
                rng = np.random.default_rng(mc.seed_posthoc(name, scen, frac, rep))
                removed = rng.choice(pool, size=take, replace=False)
                got = mc.exposure_for_removed(arrs, removed, tot)
                post_a = (z_tot - got["zero_removed"]) / (n_rows - got["rows_removed"])
                keep = np.ones(n, dtype=bool)
                keep[removed] = False
                est = sklearn_slope(x[keep[person]], y[keep[person]])
                for finding, e0, er in (("A", base_a, post_a), ("B", base_b, est)):
                    bound = 0.02 if finding == "A" else mc.LOG110
                    if finding == "A":
                        lab = prop_label(e0, er, bound)
                    else:
                        lab = mc.contrast_label(e0, er, bound) if np.isfinite(er) else "UNRESOLVED"
                    post_rows.append({
                        "dataset": name, "finding": finding, "scenario": scen, "fraction": frac,
                        "replicate": rep, "grid": "posthoc_resolution", "baseline": e0,
                        "estimate": er if np.isfinite(er) else np.nan,
                        "signed_movement": (er - e0) if np.isfinite(er) else np.nan,
                        "absolute_movement": abs(er - e0) if np.isfinite(er) else np.nan,
                        "status": lab,
                        "row_share_deleted": got["row_fraction"],
                        "activity_share_deleted": got["activity_fraction"],
                    })
            print(name, scen, frac, "POSTHOC", flush=True)
    pd.DataFrame(post_rows).to_parquet(post_path, index=False)
    del pack, arrs, x, y
    print(name, "SAVED", round(time.perf_counter() - t0, 1), flush=True)


def combine_and_match():
    banks = [pd.read_parquet(DER / f"random_bank_{name}.parquet") for name in LOADERS]
    bank = pd.concat(banks, ignore_index=True)
    bank.to_parquet(DER / "random_bank_extra.parquet", index=False)
    posts = [pd.read_parquet(DER / f"posthoc_{name}.parquet") for name in LOADERS]
    post = pd.concat(posts, ignore_index=True)
    post.to_parquet(DER / "posthoc_resolution.parquet", index=False)
    dose = []
    for keys, sub in post.groupby(["dataset", "finding", "scenario", "fraction"]):
        dose.append({
            "dataset": keys[0], "finding": keys[1], "scenario": keys[2], "fraction": keys[3],
            "grid": "posthoc_resolution", "n": len(sub),
            "altered_frequency": float((sub.status == "ALTERED").mean()),
            "preserved_frequency": float((sub.status == "PRESERVED").mean()),
            "preserved_null_frequency": float((sub.status == "PRESERVED_NULL").mean()),
            "reversed_frequency": float((sub.status == "REVERSED").mean()),
            "unresolved_frequency": float((sub.status == "UNRESOLVED").mean()),
            "median_signed_movement": float(np.nanmedian(sub.signed_movement)),
            "median_absolute_movement": float(np.nanmedian(sub.absolute_movement)),
        })
    pd.DataFrame(dose).to_csv(RES / "DOSE_RESPONSE_POSTHOC.csv", index=False)
    master = pd.read_parquet(DER / "draw_level_master.parquet")
    mc.matching(master, bank)
    print("MATCH_AND_DOSE_WRITTEN", "bank_rows", len(bank), "post_rows", len(post), flush=True)


def main():
    for name in LOADERS:
        one_dataset(name)
    combine_and_match()


if __name__ == "__main__":
    main()
