#!/usr/bin/env python3
"""Exposure accounting, person-level influence, local reassessment, and validation.

Reconstructs the deletion draws from the recorded seeds.
Primary bounds and dataset definitions are those of the primary simulation.
"""

from __future__ import annotations


import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from lrr.paths import DEPTH as OUT, PRIMARY  # noqa: E402
from lrr.primary import load_hx, load_kdd, load_oulad  # noqa: E402
from lrr.design import (  # noqa: E402
    BASE,
    DS,
    FRACTIONS,
    LOG110,
    LOG_GRID,
    contrast_label,
    prop_label,
    quintile_pool,
    seed_for,
)

OUT.mkdir(parents=True, exist_ok=True)
REP = pd.read_parquet(PRIMARY / "primary_replicates.parquet")
_CLF = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)

# Predeclared local predictors. Written before any local correlation is computed.
LOCAL_PREDICTORS = [
    "local_n",
    "baseline_engagement",
    "baseline_slope",
    "unsuccessful_prevalence",
    "mean_activity",
    "sd_activity",
    "median_person_removal_fraction",
    "median_row_removal_fraction",
    "median_activity_removal_fraction",
    "median_zero_removal_fraction",
]


def sklearn_slope(x, y):
    y = np.asarray(y)
    if len(y) < 50 or np.unique(y).size < 2:
        return np.nan
    _CLF.fit(np.asarray(x, dtype=float).reshape(-1, 1), y)
    return float(_CLF.coef_.ravel()[0])


def newton_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) < 50 or np.unique(y).size < 2:
        return np.nan
    beta0 = 0.0
    beta1 = 0.0
    for _ in range(30):
        eta = np.clip(beta0 + beta1 * x, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        z = eta + (y - p) / w
        sw = w.sum()
        sx = (w * x).sum()
        sx2 = (w * x * x).sum()
        sz = (w * z).sum()
        sxz = (w * x * z).sum()
        det = sw * sx2 - sx * sx
        if abs(det) < 1e-18:
            return np.nan
        n0 = (sx2 * sz - sx * sxz) / det
        n1 = (sw * sxz - sx * sz) / det
        if max(abs(n0 - beta0), abs(n1 - beta1)) < 1e-12:
            return float(n1)
        beta0, beta1 = n0, n1
    return float(beta1)


def bincount_sum(person, value, n):
    return np.bincount(person, weights=np.asarray(value, dtype=float), minlength=n).astype(float)


def person_arrays(name, pack):
    n = len(pack["ids"])
    if name == "OULAD":
        frame = pack["frame"]
        p = frame["p"].to_numpy()
        early = frame["early_clicks"].to_numpy(dtype=float)
        unsuc = frame["y_unsuc"].to_numpy().astype(float)
        activity = bincount_sum(p, early, n)
        unsuc_rows = bincount_sum(p, unsuc, n)
        zero = pack["z"].astype(float)
        nreg = pack["nreg"].astype(float)
    elif name == "KDD":
        enr = pack["enr"]
        p = enr["p"].to_numpy()
        activity = pack["s_early"].astype(float)
        unsuc_rows = bincount_sum(p, (enr["dropout"].to_numpy() == 1).astype(float), n)
        zero = pack["z"].astype(float)
        nreg = pack["nreg"].astype(float)
    else:
        df = pack["df"]
        p = df["p"].to_numpy()
        viewed0 = (df["viewed"] == "0").to_numpy()
        nev = pd.to_numeric(df["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce").to_numpy()
        use_b = ~((df["viewed"] == "1").to_numpy() & ~np.isfinite(nev))
        nev_filled = nev.copy()
        nev_filled[viewed0] = 0.0
        mass = np.where(use_b, np.nan_to_num(nev_filled, nan=0.0), 0.0)
        activity = bincount_sum(p, mass, n)
        unsuc_rows = bincount_sum(p, (df["certified"] == "0").astype(float), n)
        zero = pack["z"].astype(float)
        nreg = pack["nreg"].astype(float)
    return {
        "nreg": nreg,
        "zero": zero,
        "engaged": nreg - zero,
        "activity": activity,
        "unsuc_rows": unsuc_rows,
        "suc_rows": nreg - unsuc_rows,
    }


def totals(arrs):
    return {k: float(v.sum()) for k, v in arrs.items()}


def exposure_for_removed(arrs, removed, tot):
    def frac(key):
        removed_sum = float(arrs[key][removed].sum())
        den = tot[key]
        return removed_sum, (removed_sum / den if den > 0 else np.nan)
    n_removed = int(len(removed))
    rows_removed, row_frac = frac("nreg")
    act_removed, act_frac = frac("activity")
    zero_removed, zero_frac = frac("zero")
    eng_removed, eng_frac = frac("engaged")
    uns_removed, uns_frac = frac("unsuc_rows")
    suc_removed, suc_frac = frac("suc_rows")
    nreg = arrs["nreg"][removed]
    return {
        "n_removed": n_removed,
        "nominal_fraction": n_removed / len(arrs["nreg"]),
        "rows_removed": rows_removed,
        "row_fraction": row_frac,
        "activity_removed": act_removed,
        "activity_fraction": act_frac,
        "zero_removed": zero_removed,
        "zero_fraction": zero_frac,
        "engaged_removed": eng_removed,
        "engaged_fraction": eng_frac,
        "unsuc_removed": uns_removed,
        "unsuc_fraction": uns_frac,
        "suc_removed": suc_removed,
        "suc_fraction": suc_frac,
        "mean_rows_per_removed": float(nreg.mean()) if n_removed else np.nan,
        "share_removed_multi_registration": float(np.mean(nreg > 1)) if n_removed else np.nan,
    }


def draw_removed(name, n, pools, scen, frac, rep):
    if scen == "R4":
        rng = np.random.default_rng(BASE + 100000 * DS[name] + 1000 * 3 + rep)
        perm = rng.permutation(n)
        n_req = int(round(frac * n))
        return perm[:n_req]
    pool = pools[scen]
    n_req = int(round(frac * n))
    take = min(n_req, len(pool))
    rng = np.random.default_rng(seed_for(name, scen, frac, rep))
    return rng.choice(pool, size=take, replace=False)


def build_exposure(name, arrs, pools):
    n = len(arrs["nreg"])
    tot = totals(arrs)
    rows = []
    jobs = [("R1", 400), ("R2", 400), ("R3", 400), ("R4", 100)]
    for scen, nrep in jobs:
        for frac in FRACTIONS:
            for rep in range(nrep):
                removed = draw_removed(name, n, pools, scen, frac, rep)
                rec = exposure_for_removed(arrs, removed, tot)
                rec.update({
                    "dataset": name,
                    "scenario": scen,
                    "fraction": frac,
                    "replicate": rep,
                    "n_persons": n,
                })
                rows.append(rec)
    return pd.DataFrame(rows), tot


def jaccard_removed(name, n, pools, scen, frac, nrep=400, n_pairs=40):
    sets = []
    for rep in range(nrep):
        sets.append(draw_removed(name, n, pools, scen, frac, rep))
    ref = set(sets[0].tolist())
    vs0 = []
    for other in sets[1:]:
        b = set(other.tolist())
        inter = len(ref & b)
        union = len(ref) + len(b) - inter
        vs0.append(inter / union if union else np.nan)
    rng = np.random.default_rng(20260925 + 16000 + DS[name])
    pair_vals = []
    for _ in range(n_pairs):
        i, j = rng.choice(nrep, size=2, replace=False)
        a = set(sets[int(i)].tolist())
        b = set(sets[int(j)].tolist())
        inter = len(a & b)
        union = len(a) + len(b) - inter
        pair_vals.append(inter / union if union else np.nan)
    return {
        "dataset": name,
        "scenario": scen,
        "fraction": frac,
        "median_jaccard_vs_replicate0": float(np.median(vs0)),
        "median_jaccard_random_pairs": float(np.median(pair_vals)),
        "n_pairs": n_pairs,
    }


def one_step_slope_influence(person, x, y, n_persons):
    """Cluster one-step change in the slope after deleting one person's rows.

    At the full-sample coefficient, the reduced-sample score equals minus the
    cluster score s_c. One Newton step on the reduced information matrix is
    beta_new = beta - inv(A - A_c) s_c, so the returned change is -inv(A - A_c) s_c.
    """
    sk = sklearn_slope(x, y)
    if not np.isfinite(sk):
        return np.full(n_persons, np.nan), sk
    # recover intercept from the same sklearn fit
    _CLF.fit(np.asarray(x, dtype=float).reshape(-1, 1), np.asarray(y))
    beta0 = float(_CLF.intercept_.ravel()[0])
    beta1 = float(_CLF.coef_.ravel()[0])
    eta = np.clip(beta0 + beta1 * x, -30, 30)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1.0 - p)
    r = y - p
    a00 = w.sum()
    a01 = (w * x).sum()
    a11 = (w * x * x).sum()
    c00 = np.bincount(person, weights=w, minlength=n_persons)
    c01 = np.bincount(person, weights=w * x, minlength=n_persons)
    c11 = np.bincount(person, weights=w * x * x, minlength=n_persons)
    s0 = np.bincount(person, weights=r, minlength=n_persons)
    s1 = np.bincount(person, weights=r * x, minlength=n_persons)
    m00 = a00 - c00
    m01 = a01 - c01
    m11 = a11 - c11
    det = m00 * m11 - m01 * m01
    ok = (c00 > 0) & (np.abs(det) > 1e-14)
    d1 = np.full(n_persons, np.nan)
    d1[ok] = -((-m01[ok] * s0[ok] + m00[ok] * s1[ok]) / det[ok])
    return d1, beta1


def exact_prevalence_influence(nreg, zero):
    n = nreg.sum()
    z = zero.sum()
    p0 = z / n
    denom = n - nreg
    ok = denom > 0
    p1 = np.full(len(nreg), np.nan)
    p1[ok] = (z - zero[ok]) / denom[ok]
    return p1 - p0


def influence_tables(name, pack, arrs, pool_r2, pool_r3):
    n = len(pack["ids"])
    inf_a = exact_prevalence_influence(arrs["nreg"], arrs["zero"])
    d1, beta = one_step_slope_influence(
        pack["cohort_p"], pack["cohort_x"], pack["cohort_y"], n
    )
    # validation sample: exact refit versus one-step
    eligible = np.flatnonzero(np.isfinite(d1))
    rng = np.random.default_rng(20260925 + 15000 + DS[name])
    take = min(25, len(eligible))
    sample = rng.choice(eligible, size=take, replace=False)
    approx, exact = [], []
    x, y, person = pack["cohort_x"], pack["cohort_y"], pack["cohort_p"]
    for pid in sample:
        keep = person != pid
        exact.append(sklearn_slope(x[keep], y[keep]) - beta)
        approx.append(d1[pid])
    approx = np.asarray(approx)
    exact = np.asarray(exact)
    valid = np.isfinite(approx) & np.isfinite(exact)
    if valid.sum() >= 5:
        rho_val = float(spearmanr(approx[valid], exact[valid]).statistic)
        max_err = float(np.max(np.abs(approx[valid] - exact[valid])))
        med_err = float(np.median(np.abs(approx[valid] - exact[valid])))
    else:
        rho_val = max_err = med_err = np.nan
    both = np.isfinite(inf_a) & np.isfinite(d1)
    rho_ab = float(spearmanr(np.abs(inf_a[both]), np.abs(d1[both])).statistic) if both.sum() > 10 else np.nan
    person_df = pd.DataFrame({
        "dataset": name,
        "person": np.arange(n),
        "influence_A": inf_a,
        "influence_B": d1,
        "in_low_activity": np.isin(np.arange(n), pool_r2),
        "in_unsuccessful": np.isin(np.arange(n), pool_r3),
        "nreg": arrs["nreg"],
        "activity": arrs["activity"],
    })
    overlap_rows = []
    for pct in (1, 5, 10):
        overlap_rows.append(overlap_row(name, inf_a, d1, pct))
    enrich_rows = []
    for pool_name, mask in (
        ("low_activity", person_df["in_low_activity"].to_numpy()),
        ("unsuccessful", person_df["in_unsuccessful"].to_numpy()),
    ):
        for finding, values in (("A", inf_a), ("B", d1)):
            enrich_rows.append(enrichment_row(name, pool_name, finding, values, mask))
    validation = {
        "dataset": name,
        "n_validation_persons": int(valid.sum()),
        "spearman_onestep_vs_exact": rho_val,
        "max_abs_error": max_err,
        "median_abs_error": med_err,
        "spearman_abs_influence_A_B": rho_ab,
        "n_persons_both_findings": int(both.sum()),
        "baseline_slope": beta,
        "estimator_B": "cluster_onestep_from_sklearn_lbfgs",
        "estimator_A": "exact_leave_one_person_prevalence",
    }
    return person_df, overlap_rows, enrich_rows, validation


def top_set(values, pct):
    finite = np.isfinite(values)
    idx = np.flatnonzero(finite)
    k = max(1, int(round(pct / 100 * len(idx))))
    order = idx[np.argsort(-np.abs(values[idx]))]
    return set(order[:k].tolist()), idx


def overlap_row(name, inf_a, inf_b, pct):
    a, _ = top_set(inf_a, pct)
    b, _ = top_set(inf_b, pct)
    inter = len(a & b)
    union = len(a | b)
    return {
        "dataset": name,
        "top_percent": pct,
        "n_A": len(a),
        "n_B": len(b),
        "intersection": inter,
        "jaccard": inter / union if union else np.nan,
    }


def enrichment_row(name, pool_name, finding, values, pool_mask):
    finite = np.isfinite(values)
    mask = pool_mask & finite
    base = finite
    out = {"dataset": name, "pool": pool_name, "finding": finding}
    for pct in (1, 5, 10):
        top, eligible = top_set(values, pct)
        top_mask = np.zeros(len(values), dtype=bool)
        top_mask[list(top)] = True
        in_pool = int((top_mask & mask).sum())
        pool_n = int(mask.sum())
        elig_n = int(base.sum())
        rate_pool = in_pool / pool_n if pool_n else np.nan
        rate_base = len(top) / elig_n if elig_n else np.nan
        out[f"top{pct}_count_in_pool"] = in_pool
        out[f"top{pct}_rate_in_pool"] = rate_pool
        out[f"top{pct}_base_rate"] = rate_base
        out[f"top{pct}_enrichment"] = rate_pool / rate_base if rate_base else np.nan
    out["pool_n"] = int(mask.sum())
    out["eligible_n"] = int(base.sum())
    return out


def pool_composition(name, arrs, pool_r2, pool_r3):
    n = len(arrs["nreg"])
    r2 = np.zeros(n, dtype=bool)
    r3 = np.zeros(n, dtype=bool)
    r2[pool_r2] = True
    r3[pool_r3] = True
    both = r2 & r3
    def block(mask, label):
        return {
            "dataset": name,
            "pool": label,
            "persons": int(mask.sum()),
            "person_share": float(mask.mean()),
            "rows": float(arrs["nreg"][mask].sum()),
            "row_share": float(arrs["nreg"][mask].sum() / arrs["nreg"].sum()),
            "activity_share": float(arrs["activity"][mask].sum() / max(arrs["activity"].sum(), 1e-12)),
            "zero_row_share": float(arrs["zero"][mask].sum() / max(arrs["zero"].sum(), 1e-12)),
            "unsuc_row_share": float(arrs["unsuc_rows"][mask].sum() / max(arrs["unsuc_rows"].sum(), 1e-12)),
            "mean_rows_per_person": float(arrs["nreg"][mask].mean()) if mask.any() else np.nan,
            "share_multi_registration": float(np.mean(arrs["nreg"][mask] > 1)) if mask.any() else np.nan,
            "mean_activity_per_person": float(arrs["activity"][mask].mean()) if mask.any() else np.nan,
            "median_activity_per_person": float(np.median(arrs["activity"][mask])) if mask.any() else np.nan,
        }
    inter = int(both.sum())
    union = int((r2 | r3).sum())
    rows = [block(r2, "low_activity"), block(r3, "unsuccessful"), block(both, "overlap")]
    rows.append({
        "dataset": name,
        "pool": "overlap_summary",
        "persons": inter,
        "person_share": inter / n,
        "rows": np.nan,
        "row_share": np.nan,
        "activity_share": np.nan,
        "zero_row_share": np.nan,
        "unsuc_row_share": np.nan,
        "mean_rows_per_person": np.nan,
        "share_multi_registration": np.nan,
        "mean_activity_per_person": np.nan,
        "median_activity_per_person": np.nan,
        "jaccard": inter / union if union else np.nan,
        "share_of_low_activity_also_unsuccessful": inter / r2.sum() if r2.any() else np.nan,
        "share_of_unsuccessful_also_low_activity": inter / r3.sum() if r3.any() else np.nan,
    })
    # attach overlap stats onto the summary row only; others get nan columns
    for rec in rows:
        rec.setdefault("jaccard", np.nan)
        rec.setdefault("share_of_low_activity_also_unsuccessful", np.nan)
        rec.setdefault("share_of_unsuccessful_also_low_activity", np.nan)
    return rows


def local_contexts(name, pack):
    """Per-context sufficient statistics for A and row arrays for B."""
    contexts = []
    if name == "OULAD":
        frame = pack["frame"]
        for loc, sub in frame.groupby("loc", sort=True):
            p = sub["p"].to_numpy()
            early = sub["early_clicks"].to_numpy(dtype=float)
            cohort = sub.loc[sub["enrolled_day27"]]
            contexts.append({
                "context": str(loc),
                "n_rows": len(sub),
                "persons": p,
                "zero": (early == 0).astype(float),
                "activity": early,
                "unsuc": sub["y_unsuc"].to_numpy().astype(float),
                "b_person": cohort["p"].to_numpy(),
                "b_x": np.log2(1 + cohort["early_clicks"].to_numpy()),
                "b_y": cohort["y_unsuc"].to_numpy().astype(float),
            })
    elif name == "KDD":
        enr = pack["enr"]
        for loc, sub in enr.groupby("course_id", sort=True):
            a = sub["a013"].to_numpy(dtype=float)
            contexts.append({
                "context": str(loc),
                "n_rows": len(sub),
                "persons": sub["p"].to_numpy(),
                "zero": (a == 0).astype(float),
                "activity": a,
                "unsuc": (sub["dropout"].to_numpy() == 1).astype(float),
                "b_person": sub["p"].to_numpy(),
                "b_x": np.log2(1 + a),
                "b_y": (sub["dropout"].to_numpy() == 1).astype(float),
            })
    else:
        df = pack["df"]
        for loc, sub in df.groupby("course_id", sort=True):
            viewed0 = (sub["viewed"] == "0").to_numpy()
            nev = pd.to_numeric(sub["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce").to_numpy()
            use = ~((sub["viewed"] == "1").to_numpy() & ~np.isfinite(nev))
            nev_f = np.where(viewed0, 0.0, np.nan_to_num(nev, nan=0.0))
            d = sub.loc[use]
            nev_d = nev_f[use]
            contexts.append({
                "context": str(loc),
                "n_rows": len(sub),
                "persons": sub["p"].to_numpy(),
                "zero": viewed0.astype(float),
                "activity": np.where(use, nev_f, 0.0),
                "unsuc": (sub["certified"] == "0").astype(float),
                "b_person": d["p"].to_numpy(),
                "b_x": np.log2(1 + nev_d),
                "b_y": (d["certified"].to_numpy() == "0").astype(float),
            })
    return contexts


def local_repeated(name, pack, pools, contexts):
    n = len(pack["ids"])
    pool = pools["R2"]
    n_req = int(round(0.20 * n))
    take = min(n_req, len(pool))
    # baselines
    prepared = []
    for ctx in contexts:
        base_a = float(ctx["zero"].mean()) if ctx["n_rows"] >= 50 else np.nan
        base_b = sklearn_slope(ctx["b_x"], ctx["b_y"])
        ctx["b_act"] = np.exp2(ctx["b_x"]) - 1.0
        ctx["b_act_total"] = float(ctx["b_act"].sum()) if len(ctx["b_act"]) else 0.0
        prepared.append((ctx, base_a, base_b))
    # newton vs sklearn on replicate 0, all contexts
    removed0 = draw_removed(name, n, pools, "R2", 0.20, 0)
    mask0 = np.ones(n, dtype=bool)
    mask0[removed0] = False
    max_err = 0.0
    for ctx, base_a, base_b in prepared:
        keep = mask0[ctx["b_person"]]
        if int(keep.sum()) < 50:
            continue
        sk = sklearn_slope(ctx["b_x"][keep], ctx["b_y"][keep])
        nw = newton_slope(ctx["b_x"][keep], ctx["b_y"][keep])
        if np.isfinite(sk) and np.isfinite(nw):
            max_err = max(max_err, abs(sk - nw))
    use_newton = max_err < 1e-5
    print(name, "LOCAL_NEWTON_MAX_ERR", max_err, "USE_NEWTON", use_newton, flush=True)
    slope_fn = newton_slope if use_newton else sklearn_slope
    rows = []
    bound = LOG110
    for rep in range(400):
        removed = draw_removed(name, n, pools, "R2", 0.20, rep)
        mask = np.ones(n, dtype=bool)
        mask[removed] = False
        for ctx, base_a, base_b in prepared:
            keep_a = mask[ctx["persons"]]
            n_post = int(keep_a.sum())
            if ctx["n_rows"] < 50 or n_post < 50 or not np.isfinite(base_a):
                est_a = np.nan
                lab_a = "UNRESOLVED"
            else:
                est_a = float(ctx["zero"][keep_a].mean())
                lab_a = prop_label(base_a, est_a, 0.02)
            keep_b = mask[ctx["b_person"]]
            n_b = int(keep_b.sum())
            b_act = ctx["b_act"]
            act_tot_b = ctx["b_act_total"]
            if n_b < 50 or not np.isfinite(base_b):
                est_b = np.nan
                lab_b = "UNRESOLVED"
                act_frac_b = np.nan
            else:
                est_b = slope_fn(ctx["b_x"][keep_b], ctx["b_y"][keep_b])
                lab_b = contrast_label(base_b, est_b, bound) if np.isfinite(est_b) else "UNRESOLVED"
                act_frac_b = 1 - float(b_act[keep_b].sum()) / act_tot_b if act_tot_b > 0 else np.nan
            zero_tot = float(ctx["zero"].sum())
            act_tot = float(ctx["activity"].sum())
            rows.append({
                "dataset": name,
                "context": ctx["context"],
                "replicate": rep,
                "finding": "A",
                "baseline": base_a,
                "estimate": est_a,
                "signed_movement": est_a - base_a if np.isfinite(est_a) else np.nan,
                "absolute_movement": abs(est_a - base_a) if np.isfinite(est_a) else np.nan,
                "status": lab_a,
                "n_base": ctx["n_rows"],
                "n_post": n_post,
                "person_removal_fraction": 1 - (len(np.unique(ctx["persons"][keep_a])) / max(len(np.unique(ctx["persons"])), 1)),
                "row_removal_fraction": 1 - n_post / ctx["n_rows"],
                "activity_removal_fraction": 1 - float(ctx["activity"][keep_a].sum()) / act_tot if act_tot > 0 else np.nan,
                "zero_removal_fraction": 1 - float(ctx["zero"][keep_a].sum()) / zero_tot if zero_tot > 0 else np.nan,
            })
            rows.append({
                "dataset": name,
                "context": ctx["context"],
                "replicate": rep,
                "finding": "B",
                "baseline": base_b,
                "estimate": est_b,
                "signed_movement": est_b - base_b if np.isfinite(est_b) and np.isfinite(base_b) else np.nan,
                "absolute_movement": abs(est_b - base_b) if np.isfinite(est_b) and np.isfinite(base_b) else np.nan,
                "status": lab_b,
                "n_base": int(len(ctx["b_y"])),
                "n_post": n_b,
                "person_removal_fraction": 1 - (len(np.unique(ctx["b_person"][keep_b])) / max(len(np.unique(ctx["b_person"])), 1)) if len(ctx["b_person"]) else np.nan,
                "row_removal_fraction": 1 - n_b / len(ctx["b_y"]) if len(ctx["b_y"]) else np.nan,
                "activity_removal_fraction": act_frac_b,
                "zero_removal_fraction": np.nan,
            })
        if rep % 50 == 0:
            print(name, "LOCAL_REP", rep, flush=True)
    # near-bound sklearn confirmation when newton was used
    if use_newton:
        df = pd.DataFrame(rows)
        b = df[df.finding == "B"]
        close = b[np.isfinite(b.absolute_movement) & ((b.absolute_movement - LOG110).abs() < 1e-3)]
        print(name, "NEAR_BOUND_REFITS", len(close), flush=True)
        ctx_map = {c["context"]: c for c, _, _ in prepared}
        for rec in close.itertuples(index=False):
            removed = draw_removed(name, n, pools, "R2", 0.20, int(rec.replicate))
            mask = np.ones(n, dtype=bool)
            mask[removed] = False
            ctx = ctx_map[rec.context]
            keep = mask[ctx["b_person"]]
            est = sklearn_slope(ctx["b_x"][keep], ctx["b_y"][keep])
            base = rec.baseline
            lab = contrast_label(base, est, LOG110) if np.isfinite(est) else "UNRESOLVED"
            sel = (df.context == rec.context) & (df.replicate == rec.replicate) & (df.finding == "B")
            df.loc[sel, "estimate"] = est
            df.loc[sel, "signed_movement"] = est - base if np.isfinite(est) else np.nan
            df.loc[sel, "absolute_movement"] = abs(est - base) if np.isfinite(est) else np.nan
            df.loc[sel, "status"] = lab
        return df
    return pd.DataFrame(rows)


def summarize_local(local_df, contexts_meta):
    rows = []
    grids = {"A": [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05], "B": LOG_GRID}
    for (ds, ctx, finding), sub in local_df.groupby(["dataset", "context", "finding"], sort=True):
        n = len(sub)
        st = sub["status"].value_counts()
        abs_m = sub["absolute_movement"].to_numpy(dtype=float)
        signed = sub["signed_movement"].to_numpy(dtype=float)
        base = float(sub["baseline"].iloc[0])
        rec = {
            "dataset": ds,
            "context": ctx,
            "finding": finding,
            "n_valid_replicates": int(np.isfinite(abs_m).sum()),
            "n_replicates": n,
            "median_signed": float(np.nanmedian(signed)),
            "median_abs": float(np.nanmedian(abs_m)),
            "q05_abs": float(np.nanpercentile(abs_m, 5)),
            "q25_abs": float(np.nanpercentile(abs_m, 25)),
            "q75_abs": float(np.nanpercentile(abs_m, 75)),
            "q95_abs": float(np.nanpercentile(abs_m, 95)),
            "alteration_frequency": float(st.get("ALTERED", 0) / n),
            "reversal_frequency": float(st.get("REVERSED", 0) / n),
            "unresolved_frequency": float(st.get("UNRESOLVED", 0) / n),
            "baseline": base,
            "median_person_removal_fraction": float(sub["person_removal_fraction"].median()),
            "median_row_removal_fraction": float(sub["row_removal_fraction"].median()),
            "median_activity_removal_fraction": float(sub["activity_removal_fraction"].median()),
            "median_zero_removal_fraction": float(sub["zero_removal_fraction"].median()),
        }
        for b in grids[finding]:
            if finding == "A":
                labs = [prop_label(base, est, b) if np.isfinite(est) else "UNRESOLVED" for est in sub["estimate"]]
            else:
                labs = [contrast_label(base, est, b) if np.isfinite(est) else "UNRESOLVED" for est in sub["estimate"]]
            rec[f"alter_freq_tol_{b:.6f}"] = float(np.mean([lab == "ALTERED" for lab in labs]))
        rows.append(rec)
    summary = pd.DataFrame(rows)
    # attach static context features from finding A/B baselines already in summary
    return summary


def context_features(name, contexts):
    rows = []
    for ctx in contexts:
        rows.append({
            "dataset": name,
            "context": ctx["context"],
            "local_n": ctx["n_rows"],
            "baseline_engagement": float(ctx["zero"].mean()) if ctx["n_rows"] else np.nan,
            "unsuccessful_prevalence": float(ctx["unsuc"].mean()) if ctx["n_rows"] else np.nan,
            "mean_activity": float(ctx["activity"].mean()) if ctx["n_rows"] else np.nan,
            "sd_activity": float(ctx["activity"].std(ddof=0)) if ctx["n_rows"] else np.nan,
            "baseline_slope": sklearn_slope(ctx["b_x"], ctx["b_y"]),
        })
    return pd.DataFrame(rows)


def fragility(summary, features):
    b = summary[summary.finding == "B"].merge(features, on=["dataset", "context"], how="left", suffixes=("", "_feat"))
    # baseline_slope already in features; summary also has baseline
    rows = []
    for ds, sub in b.groupby("dataset"):
        y = sub["alteration_frequency"].to_numpy(dtype=float)
        for pred in LOCAL_PREDICTORS:
            if pred not in sub.columns:
                # removal fractions live on the summary
                continue
            x = sub[pred].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 5 or np.unique(x[ok]).size < 2 or np.unique(y[ok]).size < 2:
                rho, p = np.nan, np.nan
            else:
                res = spearmanr(x[ok], y[ok])
                rho, p = float(res.statistic), float(res.pvalue)
            rows.append({
                "dataset": ds,
                "finding": "B",
                "predictor": pred,
                "n_contexts": int(ok.sum()),
                "spearman": rho,
                "pvalue": p,
                "role": "descriptive" if ds != "HX" else "descriptive_n5_not_a_general_predictor",
            })
    out = pd.DataFrame(rows)
    # Holm within OULAD and within KDD, across the predeclared predictors
    out["holm_p"] = np.nan
    for ds in ("OULAD", "KDD"):
        m = out.dataset == ds
        p = out.loc[m, "pvalue"].to_numpy(dtype=float)
        if np.isfinite(p).sum() == 0:
            continue
        adj = holm(np.where(np.isfinite(p), p, 1.0))
        out.loc[m, "holm_p"] = adj
    return out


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


def exposure_associations(exp, rep):
    move = rep[rep.finding.isin(["A", "B"])][
        ["dataset", "finding", "scenario", "fraction", "replicate", "absolute_movement"]
    ]
    merged = exp.merge(move, on=["dataset", "scenario", "fraction", "replicate"], how="inner")
    predictors = {
        "nominal_fraction": "nominal_fraction",
        "row_fraction": "row_fraction",
        "zero_fraction": "zero_fraction",
        "activity_fraction": "activity_fraction",
        "unsuc_fraction": "unsuc_fraction",
    }
    rows = []
    for (ds, finding, scen, frac), sub in merged.groupby(["dataset", "finding", "scenario", "fraction"]):
        y = sub["absolute_movement"].to_numpy(dtype=float)
        for label, col in predictors.items():
            x = sub[col].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 20 or np.unique(np.round(x[ok], 10)).size < 2:
                rho = np.nan
            else:
                rho = float(spearmanr(x[ok], y[ok]).statistic)
            rows.append({
                "dataset": ds,
                "finding": finding,
                "scenario": scen,
                "fraction": frac,
                "predictor": label,
                "spearman": rho,
                "n": int(ok.sum()),
                "scope": "within_fraction_replicates",
            })
    return merged, pd.DataFrame(rows)


def exposure_summary(exp):
    metrics = [
        "nominal_fraction", "row_fraction", "activity_fraction", "zero_fraction",
        "engaged_fraction", "unsuc_fraction", "suc_fraction",
        "mean_rows_per_removed", "share_removed_multi_registration",
    ]
    rows = []
    for key, sub in exp.groupby(["dataset", "scenario", "fraction"], sort=True):
        rec = {"dataset": key[0], "scenario": key[1], "fraction": key[2], "n": len(sub)}
        for m in metrics:
            rec[f"median_{m}"] = float(sub[m].median())
            rec[f"q05_{m}"] = float(sub[m].quantile(0.05))
            rec[f"q95_{m}"] = float(sub[m].quantile(0.95))
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    print("LOAD", flush=True)
    packs = {"OULAD": load_oulad(), "KDD": load_kdd(), "HX": load_hx()}
    exposure_parts = []
    overlap_all = []
    enrich_all = []
    validations = []
    pool_rows = []
    jaccard_rows = []
    local_parts = []
    feature_parts = []
    for name, pack in packs.items():
        print("DATASET", name, flush=True)
        arrs = person_arrays(name, pack)
        n = len(pack["ids"])
        pool_r2 = quintile_pool(np.arange(n), pack["act"])
        pool_r3 = np.flatnonzero(pack["unsuc"])
        pools = {"R1": np.arange(n), "R2": pool_r2, "R3": pool_r3}
        exp, _tot = build_exposure(name, arrs, pools)
        exposure_parts.append(exp)
        for scen in ("R1", "R2", "R3"):
            jaccard_rows.append(jaccard_removed(name, n, pools, scen, 0.20))
        print(name, "EXPOSURE", len(exp), flush=True)
        pool_rows.extend(pool_composition(name, arrs, pool_r2, pool_r3))
        person_df, ov, en, val = influence_tables(name, pack, arrs, pool_r2, pool_r3)
        person_df.to_parquet(OUT / f"person_influence_{name}.parquet", index=False)
        overlap_all.extend(ov)
        enrich_all.extend(en)
        validations.append(val)
        print(name, "INFLUENCE", val, flush=True)
        contexts = local_contexts(name, pack)
        feature_parts.append(context_features(name, contexts))
        local_parts.append(local_repeated(name, pack, pools, contexts))
        print(name, "LOCAL_DONE", flush=True)
    exp = pd.concat(exposure_parts, ignore_index=True)
    exp.to_parquet(OUT / "exposure_replicates.parquet", index=False)
    exposure_summary(exp).to_csv(OUT / "exposure_summary.csv", index=False)
    merged, assoc = exposure_associations(exp, REP)
    # movement file is large; store the join for A/B only
    merged.to_parquet(OUT / "exposure_vs_movement.parquet", index=False)
    assoc.to_csv(OUT / "exposure_vs_movement_spearman.csv", index=False)
    pd.DataFrame(jaccard_rows).to_csv(OUT / "removal_set_overlap.csv", index=False)
    pd.DataFrame(pool_rows).to_csv(OUT / "pool_composition.csv", index=False)
    pd.DataFrame(overlap_all).to_csv(OUT / "influence_overlap.csv", index=False)
    pd.DataFrame(enrich_all).to_csv(OUT / "pool_influence_enrichment.csv", index=False)
    pd.DataFrame(validations).to_csv(OUT / "influence_validation.csv", index=False)
    local = pd.concat(local_parts, ignore_index=True)
    local.to_parquet(OUT / "local_replicates.parquet", index=False)
    features = pd.concat(feature_parts, ignore_index=True)
    features.to_csv(OUT / "local_context_features.csv", index=False)
    summary = summarize_local(local, features)
    # merge features needed by fragility that are not removal fractions
    summary = summary.merge(
        features[["dataset", "context", "local_n", "baseline_engagement", "baseline_slope",
                  "unsuccessful_prevalence", "mean_activity", "sd_activity"]],
        on=["dataset", "context"],
        how="left",
    )
    summary.to_csv(OUT / "local_unit_summary.csv", index=False)
    frag = fragility_from_summary(summary)
    frag.to_csv(OUT / "local_fragility_correlates.csv", index=False)
    print("WROTE", OUT, flush=True)


def fragility_from_summary(summary):
    b = summary[summary.finding == "B"].copy()
    rows = []
    for ds, sub in b.groupby("dataset"):
        y = sub["alteration_frequency"].to_numpy(dtype=float)
        for pred in LOCAL_PREDICTORS:
            x = sub[pred].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 5 or np.unique(np.round(x[ok], 12)).size < 2 or np.unique(np.round(y[ok], 12)).size < 2:
                rho, p = np.nan, np.nan
            else:
                res = spearmanr(x[ok], y[ok])
                rho, p = float(res.statistic), float(res.pvalue)
            rows.append({
                "dataset": ds,
                "finding": "B",
                "predictor": pred,
                "n_contexts": int(ok.sum()),
                "spearman": rho,
                "pvalue": p,
                "role": "descriptive" if ds != "HX" else "descriptive_n5_not_a_general_predictor",
            })
    out = pd.DataFrame(rows)
    out["holm_p"] = np.nan
    for ds in ("OULAD", "KDD"):
        m = (out.dataset == ds).to_numpy()
        p = out.loc[m, "pvalue"].to_numpy(dtype=float)
        adj = holm(np.where(np.isfinite(p), p, 1.0))
        out.loc[m, "holm_p"] = adj
    return out


if __name__ == "__main__":
    main()
