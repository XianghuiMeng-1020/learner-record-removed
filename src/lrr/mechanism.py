#!/usr/bin/env python3
"""Mechanism extension. Reads the primary and depth results; writes under results/mechanism/."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression

from lrr.paths import DEPTH, MECHANISM, PRIMARY  # noqa: E402

from lrr.exposure_influence import (  # noqa: E402
    draw_removed,
    exposure_for_removed,
    local_contexts,
    person_arrays,
    totals,
)
from lrr.primary import load_hx, load_kdd, load_oulad  # noqa: E402
from lrr.design import (  # noqa: E402
    DS,
    FRACTIONS,
    LOG110,
    SCEN,
    contrast_label,
    quintile_pool,
)
from lrr.cell_summaries import primary_bound  # noqa: E402

DER = MECHANISM / "derived"
RES = MECHANISM / "tables"
DIAG = MECHANISM / "diagnostics"
for p in (DER, RES, DIAG):
    p.mkdir(parents=True, exist_ok=True)

POSTHOC_BASE = 20260927
POSTHOC_FRACTIONS = [0.03, 0.04, 0.075, 0.15]
RNG_NOTE = "post hoc seeds use POSTHOC_BASE and do not call seed_for"


def seed_posthoc(ds, scen, frac, rep):
    return POSTHOC_BASE + 100000 * DS[ds] + 1000 * SCEN[scen] + 100 * POSTHOC_FRACTIONS.index(frac) + rep


def seed_bank(ds, frac, rep):
    return POSTHOC_BASE + 800000 + 100000 * DS[ds] + 10000 * FRACTIONS.index(frac) + rep


def slope_components(pack):
    x = np.asarray(pack["cohort_x"], dtype=float)
    y = np.asarray(pack["cohort_y"], dtype=float)
    person = np.asarray(pack["cohort_p"])
    n = len(pack["ids"])
    clf = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)
    clf.fit(x.reshape(-1, 1), y)
    beta0 = float(clf.intercept_.ravel()[0])
    beta1 = float(clf.coef_.ravel()[0])
    eta = np.clip(beta0 + beta1 * x, -30, 30)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1.0 - p)
    r = y - p
    a00 = float(w.sum())
    a01 = float((w * x).sum())
    a11 = float((w * x * x).sum())
    c00 = np.bincount(person, weights=w, minlength=n)
    c01 = np.bincount(person, weights=w * x, minlength=n)
    c11 = np.bincount(person, weights=w * x * x, minlength=n)
    s0 = np.bincount(person, weights=r, minlength=n)
    s1 = np.bincount(person, weights=r * x, minlength=n)
    m00 = a00 - c00
    m01 = a01 - c01
    m11 = a11 - c11
    det = m00 * m11 - m01 * m01
    ok = (c00 > 0) & (np.abs(det) > 1e-14)
    d1 = np.full(n, np.nan)
    # Same expression as exposure_influence.one_step_slope_influence: the change in the
    # slope after removing a person is -inv(A - A_c) s_c.
    d1[ok] = -((-m01[ok] * s0[ok] + m00[ok] * s1[ok]) / det[ok])
    return {
        "beta": beta1, "a00": a00, "a01": a01, "a11": a11,
        "c00": c00, "c01": c01, "c11": c11, "s0": s0, "s1": s1, "d1": d1,
    }


def group_delta(comp, idx):
    s0 = float(comp["s0"][idx].sum())
    s1 = float(comp["s1"][idx].sum())
    c00 = float(comp["c00"][idx].sum())
    c01 = float(comp["c01"][idx].sum())
    c11 = float(comp["c11"][idx].sum())
    m00 = comp["a00"] - c00
    m01 = comp["a01"] - c01
    m11 = comp["a11"] - c11
    det = m00 * m11 - m01 * m01
    if abs(det) <= 1e-14:
        return np.nan
    # Same sign convention as the person-level influence.
    return float(-((-m01 * s0 + m00 * s1) / det))


def gini(values):
    v = np.sort(np.abs(np.asarray(values, dtype=float)))
    v = v[np.isfinite(v)]
    if len(v) == 0 or v.sum() <= 0:
        return np.nan
    n = len(v)
    i = np.arange(1, n + 1)
    return float((2.0 * np.sum(i * v) / (n * v.sum())) - (n + 1) / n)


def decision_margin(e0, bound=LOG110):
    """Infimum of |delta| that changes contrast_label, starting from er=e0."""
    if not np.isfinite(e0):
        return np.nan
    base = contrast_label(e0, e0, bound)
    best = np.inf
    for sign in (1.0, -1.0):
        lo, hi = 0.0, 1e-8
        changed = False
        for _ in range(60):
            if contrast_label(e0, e0 + sign * hi, bound) != base:
                changed = True
                break
            lo = hi
            hi *= 2.0
            if hi > 5:
                break
        if not changed:
            continue
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if contrast_label(e0, e0 + sign * mid, bound) != base:
                hi = mid
            else:
                lo = mid
        best = min(best, hi)
    return float(best) if np.isfinite(best) else np.nan


def tolerance_distance(e0, er, primary, prop):
    if not (np.isfinite(e0) and np.isfinite(er)):
        return np.nan, np.nan, ""
    if prop:
        tstar = abs(er - e0)
        return tstar, abs(primary - tstar), f"ALTERED<[{tstar:.6g}]<=PRESERVED"
    a0, ar, m = abs(e0), abs(er), abs(er - e0)
    cuts = np.array(sorted({0.0, float(a0), float(ar), float(m)}))
    probes = np.concatenate([[-1e-12], (cuts[:-1] + cuts[1:]) / 2.0, [cuts[-1] + 1e-6]])
    labels = []
    for t in probes:
        tt = max(t, 0.0)
        labels.append(contrast_label(e0, er, tt) if tt > 0 else contrast_label(e0, er, 0.0))
    changing = []
    # label just to the right of each positive cut, versus just to the left
    edges = [0.0] + [float(c) for c in cuts if c > 0]
    prev = contrast_label(e0, er, 0.0)
    for c in edges[1:]:
        right = contrast_label(e0, er, c + 1e-10)
        # at the cut the rule uses <=, so evaluate the label on the closed side and the open side
        at = contrast_label(e0, er, c)
        if at != prev or right != at:
            changing.append(c)
        prev = right
    if not changing:
        return np.nan, np.nan, "|".join(labels)
    dist = min(abs(primary - c) for c in changing)
    return changing[int(np.argmin([abs(primary - c) for c in changing]))], dist, ",".join(f"{c:.6g}" for c in changing)


def oos_r2_mae(frame, features, ycol, folds):
    y = frame[ycol].to_numpy(dtype=float)
    X = frame[features].to_numpy(dtype=float)
    pred = np.full(len(frame), np.nan)
    for k in np.unique(folds):
        te = folds == k
        tr = ~te
        if tr.sum() < 20 or te.sum() < 5:
            continue
        model = LinearRegression()
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd[sd < 1e-12] = 1.0
        model.fit((X[tr] - mu) / sd, y[tr])
        pred[te] = model.predict((X[te] - mu) / sd)
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < 20:
        return np.nan, np.nan
    resid = y[ok] - pred[ok]
    var = np.var(y[ok])
    r2 = np.nan if var <= 0 else 1 - np.var(resid) / var
    return float(r2), float(np.mean(np.abs(resid)))


def run_models(draw):
    b = draw[(draw.finding == "B") & (draw.scenario.isin(["R1", "R2", "R3"])) & (draw.fraction.isin(FRACTIONS))].copy()
    b = b[np.isfinite(b.signed_movement) & np.isfinite(b.sum_signed_influence) & np.isfinite(b.row_share_deleted)]
    rows = []
    specs = {
        "A_fraction": ["person_fraction_actual"],
        "B_exposure": ["row_share_deleted", "activity_share_deleted", "unsuccessful_share_deleted", "zero_engagement_share_deleted"],
        "C_influence": ["sum_signed_influence", "abs_influence_share", "top10_share_removed"],
        "D_exposure_influence": ["row_share_deleted", "activity_share_deleted", "unsuccessful_share_deleted", "zero_engagement_share_deleted",
                                 "sum_signed_influence", "abs_influence_share", "top10_share_removed"],
    }
    for ds, sub in b.groupby("dataset"):
        folds = sub.replicate.to_numpy() % 5
        for name, cols in specs.items():
            r2, mae = oos_r2_mae(sub, cols, "signed_movement", folds)
            rows.append({"dataset": ds, "slice": "all_primary_fractions", "fraction": np.nan, "model": name,
                         "oos_r2": r2, "oos_mae": mae, "n": len(sub)})
        for frac, part in sub.groupby("fraction"):
            folds_f = part.replicate.to_numpy() % 5
            for name, cols in specs.items():
                if name == "A_fraction":
                    continue
                r2, mae = oos_r2_mae(part, cols, "signed_movement", folds_f)
                rows.append({"dataset": ds, "slice": "within_fraction", "fraction": frac, "model": name,
                             "oos_r2": r2, "oos_mae": mae, "n": len(part)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "SLOPE_EXPLANATORY_MODELS.csv", index=False)
    return out


def label_flags(label):
    return {
        "preserved_flag": int(label == "PRESERVED"),
        "altered_flag": int(label == "ALTERED"),
        "reversed_flag": int(label == "REVERSED"),
        "preserved_null_flag": int(label == "PRESERVED_NULL"),
        "unresolved_flag": int(label == "UNRESOLVED"),
    }


def build_frozen(packs):
    rep = pd.read_parquet(PRIMARY / "primary_replicates.parquet")
    exp = pd.read_parquet(DEPTH / "exposure_replicates.parquet")
    pieces = []
    identity_rows = []
    influence_check = []
    for name, pack in packs.items():
        print("DATASET", name, flush=True)
        arrs = person_arrays(name, pack)
        tot = totals(arrs)
        n = len(pack["ids"])
        pools = {
            "R1": np.arange(n),
            "R2": quintile_pool(np.arange(n), pack["act"]),
            "R3": np.flatnonzero(pack["unsuc"]),
        }
        comp = slope_components(pack)
        stored = pd.read_parquet(DEPTH / f"person_influence_{name}.parquet")
        stored = stored.sort_values("person")
        both = np.isfinite(stored.influence_B.to_numpy()) & np.isfinite(comp["d1"])
        diff = np.abs(stored.influence_B.to_numpy()[both] - comp["d1"][both])
        influence_check.append({
            "dataset": name,
            "max_abs_diff_vs_stored_influence_B": float(diff.max()) if len(diff) else np.nan,
            "median_abs_diff": float(np.median(diff)) if len(diff) else np.nan,
            "baseline_slope_refit": comp["beta"],
            "n_compared": int(both.sum()),
        })
        print(name, "INFLUENCE_CHECK", influence_check[-1], flush=True)
        if not len(diff) or diff.max() > 1e-6:
            raise SystemExit(f"influence definition mismatch for {name}")
        inf = comp["d1"]
        abs_inf = np.abs(inf)
        total_abs = float(np.nansum(abs_inf))
        finite = np.flatnonzero(np.isfinite(inf))
        order = finite[np.argsort(-abs_inf[finite])]
        top = {}
        for pct in (1, 5, 10):
            k = max(1, int(round(pct / 100 * len(order))))
            top[pct] = order[:k]
        z_tot = float(arrs["zero"].sum())
        n_rows = float(arrs["nreg"].sum())
        base_eng = z_tot / n_rows
        keys = exp[exp.dataset == name][["scenario", "fraction", "replicate", "row_fraction", "activity_fraction", "zero_fraction", "unsuc_fraction"]]
        rows = []
        max_exp_err = 0.0
        max_eng_err = 0.0
        for rec in keys.itertuples(index=False):
            removed = draw_removed(name, n, pools, rec.scenario, float(rec.fraction), int(rec.replicate))
            got = exposure_for_removed(arrs, removed, tot)
            err = max(
                abs(got["row_fraction"] - rec.row_fraction),
                abs(got["activity_fraction"] - rec.activity_fraction),
                abs(got["zero_fraction"] - rec.zero_fraction),
                abs(got["unsuc_fraction"] - rec.unsuc_fraction),
            )
            max_exp_err = max(max_exp_err, err)
            z_d = float(arrs["zero"][removed].sum())
            n_d = float(arrs["nreg"][removed].sum())
            post = (z_tot - z_d) / (n_rows - n_d)
            signed_eng = post - base_eng
            vals = inf[removed]
            finite_vals = vals[np.isfinite(vals)]
            abs_removed = float(np.abs(finite_vals).sum()) if len(finite_vals) else np.nan
            rows.append({
                "dataset": name,
                "scenario": rec.scenario,
                "fraction": float(rec.fraction),
                "replicate": int(rec.replicate),
                "n_persons_total": n,
                "n_persons_deleted": int(len(removed)),
                "person_fraction_actual": len(removed) / n,
                "rows_deleted": got["rows_removed"],
                "row_share_deleted": got["row_fraction"],
                "activity_deleted": got["activity_removed"],
                "activity_share_deleted": got["activity_fraction"],
                "zero_engagement_deleted": got["zero_removed"],
                "zero_engagement_share_deleted": got["zero_fraction"],
                "unsuccessful_deleted": got["unsuc_removed"],
                "unsuccessful_share_deleted": got["unsuc_fraction"],
                "rows_total": n_rows,
                "activity_total": tot["activity"],
                "zero_engagement_total": z_tot,
                "unsuccessful_total": tot["unsuc_rows"],
                "pool_size_persons": int(len(pools[rec.scenario])) if rec.scenario != "R4" else n,
                "engagement_movement_identity": signed_eng,
                "sum_signed_influence": float(finite_vals.sum()) if len(finite_vals) else np.nan,
                "sum_abs_influence": abs_removed,
                "abs_influence_share": abs_removed / total_abs if total_abs else np.nan,
                "positive_influence_removed": float(finite_vals[finite_vals > 0].sum()) if len(finite_vals) else np.nan,
                "negative_influence_removed": float(finite_vals[finite_vals < 0].sum()) if len(finite_vals) else np.nan,
                "mean_abs_influence_deleted": float(np.mean(np.abs(finite_vals))) if len(finite_vals) else np.nan,
                "median_abs_influence_deleted": float(np.median(np.abs(finite_vals))) if len(finite_vals) else np.nan,
                "top1_share_removed": float(np.isin(top[1], removed).mean()),
                "top5_share_removed": float(np.isin(top[5], removed).mean()),
                "top10_share_removed": float(np.isin(top[10], removed).mean()),
                "naive_sum_influence": float(np.nansum(vals)),
                "group_influence": group_delta(comp, removed),
                "n_influence_nan_deleted": int(np.sum(~np.isfinite(vals))),
            })
        part = pd.DataFrame(rows)
        # engagement identity against stored finding A
        a = rep[(rep.dataset == name) & (rep.finding == "A")][
            ["scenario", "fraction", "replicate", "signed_movement", "estimate", "baseline"]
        ]
        merged_a = part.merge(a, on=["scenario", "fraction", "replicate"], how="inner")
        eng_err = (merged_a.engagement_movement_identity - merged_a.signed_movement).abs()
        max_eng_err = float(eng_err.max())
        identity_rows.append({
            "dataset": name,
            "n_draws": int(len(merged_a)),
            "max_abs_engagement_reconstruction_error": max_eng_err,
            "median_abs_engagement_reconstruction_error": float(eng_err.median()),
            "max_abs_exposure_reconstruction_error": float(max_exp_err),
        })
        print(name, "IDENTITY", identity_rows[-1], flush=True)
        pieces.append(part.drop(columns=["engagement_movement_identity"]))
        # pool influence
        for pool_name, idx in (("low_activity", pools["R2"]), ("unsuccessful", pools["R3"])):
            vals = inf[idx]
            fin = vals[np.isfinite(vals)]
            DIAG.joinpath("pool_influence_tmp.csv")
            pd.DataFrame([{
                "dataset": name, "pool": pool_name,
                "abs_influence_share": float(np.abs(fin).sum()) / total_abs,
                "signed_balance": float(fin.sum()),
                "n_persons": int(len(idx)),
            }]).to_csv(DIAG / f"pool_influence_{name}_{pool_name}.csv", index=False)
    pd.DataFrame(influence_check).to_csv(DIAG / "influence_definition_check.csv", index=False)
    pd.DataFrame(identity_rows).to_csv(RES / "ENGAGEMENT_IDENTITY.csv", index=False)
    deletion = pd.concat(pieces, ignore_index=True)
    deletion.to_parquet(DER / "deletion_level_aggregates.parquet", index=False)
    master = rep.merge(deletion, on=["dataset", "scenario", "fraction", "replicate"], how="left")
    master["primary_tolerance"] = master.finding.map(primary_bound)
    master["signed_movement"] = master["signed_movement"]
    flags = master.status.map(label_flags).apply(pd.Series)
    master = pd.concat([master, flags], axis=1)
    master["finding_family"] = np.where(master.finding.eq("A"), "prevalence",
                                  np.where(master.finding.eq("B"), "slope", "dataset_specific"))
    master["local_or_pooled"] = "pooled"
    # random reference
    ref_rows = []
    for (ds, finding, frac), sub in master.groupby(["dataset", "finding", "fraction"], sort=False):
        rand = sub.loc[sub.scenario == "R1", "absolute_movement"].to_numpy(dtype=float)
        rmed = float(np.nanmedian(rand)) if len(rand) else np.nan
        for row in sub.itertuples(index=False):
            m = row.absolute_movement
            if not np.isfinite(m) or len(rand) == 0:
                pct = tail = amp = np.nan
            else:
                n_less = np.sum(rand < m)
                n_tie = np.sum(np.isclose(rand, m))
                pct = 100 * (n_less + 0.5 * n_tie) / len(rand)
                tail = float(np.mean(rand >= m))
                amp = m / rmed if np.isfinite(rmed) and rmed > 0 else np.nan
            ref_rows.append({
                "dataset": ds, "finding": finding, "scenario": row.scenario,
                "fraction": frac, "replicate": row.replicate,
                "random_percentile": pct, "random_tail_fraction": tail,
                "random_median_abs_movement": rmed, "amplification_if_defined": amp,
            })
    ref = pd.DataFrame(ref_rows)
    master = master.merge(ref, on=["dataset", "finding", "scenario", "fraction", "replicate"], how="left")
    master["request_to_pool_ratio"] = master.n_persons_deleted / master.pool_size
    master["pool_fraction_of_persons"] = master.pool_size / master.n_persons_total
    master.to_parquet(DER / "draw_level_master.parquet", index=False)
    print("MASTER", len(master), flush=True)
    return master


def approx_report(master):
    b = master[(master.finding == "B") & master.scenario.isin(["R1", "R2", "R3"]) & master.fraction.isin(FRACTIONS)].copy()
    rows = []
    for (ds, scen, frac), sub in b.groupby(["dataset", "scenario", "fraction"]):
        y = sub.signed_movement.to_numpy(dtype=float)
        for kind, col in (("naive_sum", "naive_sum_influence"), ("group_first_order", "group_influence")):
            x = sub[col].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 20:
                continue
            xx, yy = x[ok], y[ok]
            reg = LinearRegression().fit(xx.reshape(-1, 1), yy)
            resid = yy - (reg.intercept_ + reg.coef_[0] * xx)
            var = np.var(yy)
            rows.append({
                "dataset": ds, "scenario": scen, "fraction": frac, "approximation": kind, "n": int(ok.sum()),
                "pearson": float(np.corrcoef(xx, yy)[0, 1]),
                "spearman": float(spearmanr(xx, yy).statistic),
                "r2": float(1 - np.var(resid) / var) if var > 0 else np.nan,
                "mae": float(np.mean(np.abs(yy - xx))),
                "median_abs_error": float(np.median(np.abs(yy - xx))),
                "signed_bias_approx_minus_exact": float(np.mean(xx - yy)),
                "calibration_intercept": float(reg.intercept_),
                "calibration_slope": float(reg.coef_[0]),
                "direction_agreement": float(np.mean(np.sign(xx) == np.sign(yy))),
            })
    out = pd.DataFrame(rows)
    out.to_csv(RES / "GROUP_INFLUENCE_APPROXIMATION.csv", index=False)
    return out


def tolerance_and_dose(master):
    records = []
    bmask = master.finding.eq("A") | master.finding.eq("B") | master.finding.isin(["F2", "F3", "KR", "HG"])
    use = master.loc[bmask, ["dataset", "finding", "scenario", "fraction", "replicate", "baseline", "estimate", "signed_movement", "primary_tolerance", "status"]]
    for rec in use.itertuples(index=False):
        prop = rec.finding == "A"
        nearest, dist, cuts = tolerance_distance(rec.baseline, rec.estimate, rec.primary_tolerance, prop)
        records.append({
            "dataset": rec.dataset, "finding": rec.finding, "scenario": rec.scenario,
            "fraction": rec.fraction, "replicate": rec.replicate,
            "primary_tolerance": rec.primary_tolerance, "label_at_primary": rec.status,
            "nearest_breakpoint": nearest, "distance_to_nearest_breakpoint": dist,
            "breakpoints": cuts,
        })
    tol = pd.DataFrame(records)
    tol.to_parquet(DER / "tolerance_breakpoints.parquet", index=False)
    summary = []
    for keys, sub in tol.groupby(["dataset", "finding", "scenario", "fraction"]):
        d = sub.distance_to_nearest_breakpoint.to_numpy(dtype=float)
        d = d[np.isfinite(d)]
        if len(d) == 0:
            continue
        qs = np.percentile(d, [10, 25, 50, 75, 90])
        summary.append({
            "dataset": keys[0], "finding": keys[1], "scenario": keys[2], "fraction": keys[3],
            "n": len(d),
            "median_distance": float(qs[2]),
            "p10": float(qs[0]), "p25": float(qs[1]), "p50": float(qs[2]), "p75": float(qs[3]), "p90": float(qs[4]),
            "fraction_distance_below_10pct_of_tolerance": float(np.mean(d < 0.1 * sub.primary_tolerance.iloc[0])),
        })
    pd.DataFrame(summary).to_csv(RES / "TOLERANCE_BOUNDARY_ANALYSIS.csv", index=False)
    dose = []
    for keys, sub in master[master.scenario.isin(["R1", "R2", "R3"])].groupby(["dataset", "finding", "scenario", "fraction"]):
        dose.append({
            "dataset": keys[0], "finding": keys[1], "scenario": keys[2], "fraction": keys[3], "grid": "primary",
            "n": len(sub),
            "altered_frequency": float(sub.altered_flag.mean()),
            "preserved_frequency": float(sub.preserved_flag.mean()),
            "preserved_null_frequency": float(sub.preserved_null_flag.mean()),
            "reversed_frequency": float(sub.reversed_flag.mean()),
            "unresolved_frequency": float(sub.unresolved_flag.mean()),
            "median_signed_movement": float(np.nanmedian(sub.signed_movement)),
            "median_absolute_movement": float(np.nanmedian(sub.absolute_movement)),
            "iqr_absolute_movement": float(np.nanpercentile(sub.absolute_movement, 75) - np.nanpercentile(sub.absolute_movement, 25)),
            "p05_absolute_movement": float(np.nanpercentile(sub.absolute_movement, 5)),
            "p95_absolute_movement": float(np.nanpercentile(sub.absolute_movement, 95)),
            "median_random_percentile": float(np.nanmedian(sub.random_percentile)),
            "median_abs_influence_share": float(np.nanmedian(sub.abs_influence_share)),
        })
    pd.DataFrame(dose).to_csv(RES / "DOSE_RESPONSE_PRIMARY.csv", index=False)
    return tol


def mechanism_chain(master, models):
    rows = []
    ident = pd.read_csv(RES / "ENGAGEMENT_IDENTITY.csv")
    for _, rec in ident.iterrows():
        rows.append({
            "dataset": rec.dataset, "finding": "A", "scenario": "ALL",
            "link": "deleted rows and deleted zero rows -> engagement movement",
            "status": "deterministic" if rec.max_abs_engagement_reconstruction_error < 1e-8 else "unsupported",
            "quantity": rec.max_abs_engagement_reconstruction_error,
            "note": "maximum absolute reconstruction error",
        })
    b = models[models.slice == "all_primary_fractions"]
    for ds, sub in b.groupby("dataset"):
        get = lambda m: float(sub.loc[sub.model == m, "oos_r2"].iloc[0])
        rows.append({
            "dataset": ds, "finding": "B", "scenario": "R1-R3",
            "link": "nominal fraction -> slope movement",
            "status": "descriptive", "quantity": get("A_fraction"), "note": "out-of-sample R2",
        })
        rb, rc, rd = get("B_exposure"), get("C_influence"), get("D_exposure_influence")
        rows.append({"dataset": ds, "finding": "B", "scenario": "R1-R3", "link": "raw exposure -> slope movement",
                     "status": "strong" if rb >= 0.5 else "weak" if rb >= 0.1 else "unsupported",
                     "quantity": rb, "note": "out-of-sample R2"})
        rows.append({"dataset": ds, "finding": "B", "scenario": "R1-R3", "link": "finding-specific influence -> slope movement",
                     "status": "strong" if rc >= 0.5 else "weak" if rc >= 0.1 else "unsupported",
                     "quantity": rc, "note": "out-of-sample R2"})
        rows.append({"dataset": ds, "finding": "B", "scenario": "R1-R3", "link": "influence incremental to exposure",
                     "status": "incremental" if rd - rb > 0.02 else "no material increment",
                     "quantity": rd - rb, "note": "OOS R2 of D minus OOS R2 of B"})
    for finding in ("F2", "F3", "KR", "HG"):
        rows.append({"dataset": "", "finding": finding, "scenario": "",
                     "link": "finding-specific influence",
                     "status": "not identified", "quantity": np.nan,
                     "note": "no influence function is defined for this estimator; exposure and tolerance links still apply"})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "MECHANISM_CHAIN_SUMMARY.csv", index=False)
    return out


def local_diagnostics(packs):
    local = pd.read_parquet(DEPTH / "local_replicates.parquet")
    summary_rows = []
    draw_rows = []
    for name, pack in packs.items():
        print("LOCAL", name, flush=True)
        n = len(pack["ids"])
        pools = {"R2": quintile_pool(np.arange(n), pack["act"])}
        contexts = local_contexts(name, pack)
        low = set(pools["R2"].tolist())
        for ctx in contexts:
            persons = np.unique(ctx["b_person"])
            # local one-step on the context rows
            x = np.asarray(ctx["b_x"], dtype=float)
            y = np.asarray(ctx["b_y"], dtype=float)
            p = np.asarray(ctx["b_person"])
            if len(y) < 50 or np.unique(y).size < 2:
                continue
            clf = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)
            clf.fit(x.reshape(-1, 1), y)
            beta0 = float(clf.intercept_.ravel()[0])
            beta1 = float(clf.coef_.ravel()[0])
            eta = np.clip(beta0 + beta1 * x, -30, 30)
            pr = 1 / (1 + np.exp(-eta))
            w = pr * (1 - pr)
            r = y - pr
            # map to a compact index of persons in this context
            uniq, inv = np.unique(p, return_inverse=True)
            m = len(uniq)
            c00 = np.bincount(inv, weights=w, minlength=m)
            c01 = np.bincount(inv, weights=w * x, minlength=m)
            c11 = np.bincount(inv, weights=w * x * x, minlength=m)
            s0 = np.bincount(inv, weights=r, minlength=m)
            s1 = np.bincount(inv, weights=r * x, minlength=m)
            a00, a01, a11 = float(w.sum()), float((w * x).sum()), float((w * x * x).sum())
            det = (a00 - c00) * (a11 - c11) - (a01 - c01) ** 2
            ok = (c00 > 0) & (np.abs(det) > 1e-14)
            d1 = np.full(m, np.nan)
            d1[ok] = -((-(a01 - c01)[ok] * s0[ok] + (a00 - c00)[ok] * s1[ok]) / det[ok])
            finite = np.isfinite(d1)
            abs_d = np.abs(d1[finite])
            total = float(abs_d.sum()) if len(abs_d) else np.nan
            shares = {}
            if total and total > 0:
                order = np.argsort(-abs_d)
                for pct in (1, 5, 10):
                    k = max(1, int(round(pct / 100 * len(order))))
                    shares[pct] = float(abs_d[order[:k]].sum() / total)
                weights = abs_d / total
                hhi = float(np.sum(weights ** 2))
                max_share = float(weights.max())
            else:
                shares = {1: np.nan, 5: np.nan, 10: np.nan}
                hhi = max_share = np.nan
            in_low = np.array([pid in low for pid in uniq[finite]])
            low_share = float(np.abs(d1[finite][in_low]).sum() / total) if total and in_low.any() else 0.0
            low_signed = float(d1[finite][in_low].sum()) if in_low.any() else 0.0
            margin = decision_margin(beta1)
            # per-draw influence removed under stored R2 20% seeds
            removed_abs = []
            removed_signed = []
            for rep in range(400):
                removed = draw_removed(name, n, {"R1": np.arange(n), "R2": pools["R2"], "R3": pools["R2"]}, "R2", 0.20, rep)
                hit = np.isin(uniq, removed)
                vals = d1[hit]
                vals = vals[np.isfinite(vals)]
                removed_abs.append(float(np.abs(vals).sum() / total) if total and len(vals) else np.nan)
                removed_signed.append(float(vals.sum()) if len(vals) else np.nan)
            base_rows = local[(local.dataset == name) & (local.context == ctx["context"]) & (local.finding == "B")]
            summary_rows.append({
                "dataset": name,
                "context": ctx["context"],
                "baseline_slope": beta1,
                "decision_margin": margin,
                "n_rows": int(len(y)),
                "gini_abs_influence": gini(d1[finite]),
                "hhi_abs_influence": hhi,
                "top1_share": shares[1],
                "top5_share": shares[5],
                "top10_share": shares[10],
                "max_share": max_share,
                "low_activity_influence_share": low_share,
                "low_activity_signed_balance": low_signed,
                "median_abs_influence_share_removed": float(np.nanmedian(removed_abs)),
                "sd_abs_influence_share_removed": float(np.nanstd(removed_abs)),
                "median_signed_influence_removed": float(np.nanmedian(removed_signed)),
                "alteration_frequency": float((base_rows.status == "ALTERED").mean()) if len(base_rows) else np.nan,
                "median_person_removal_fraction": float(base_rows.person_removal_fraction.median()) if len(base_rows) else np.nan,
                "median_row_removal_fraction": float(base_rows.row_removal_fraction.median()) if len(base_rows) else np.nan,
                "median_activity_removal_fraction": float(base_rows.activity_removal_fraction.median()) if len(base_rows) else np.nan,
            })
        print(name, "LOCAL_UNITS", sum(r["dataset"] == name for r in summary_rows), flush=True)
    units = pd.DataFrame(summary_rows)
    units.to_csv(RES / "LOCAL_UNIT_DIAGNOSTICS.csv", index=False)
    return units


def local_tests(units):
    predictors = ["decision_margin", "hhi_abs_influence", "low_activity_influence_share", "median_abs_influence_share_removed"]
    rows = []
    rng = np.random.default_rng(20260927)
    for ds in ("OULAD", "KDD"):
        sub = units[units.dataset == ds]
        y = sub.alteration_frequency.to_numpy(dtype=float)
        for pred in predictors:
            x = sub[pred].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 5 or np.unique(np.round(x[ok], 10)).size < 2:
                rho, p = np.nan, np.nan
            else:
                rho = float(spearmanr(x[ok], y[ok]).statistic)
                null = np.empty(5000)
                xx, yy = x[ok], y[ok]
                for i in range(5000):
                    null[i] = spearmanr(xx, rng.permutation(yy)).statistic
                p = float((np.sum(np.abs(null) >= abs(rho)) + 1) / (len(null) + 1))
            rows.append({"dataset": ds, "predictor": pred, "spearman": rho, "permutation_p": p, "n": int(ok.sum()), "family": "primary"})
    tab = pd.DataFrame(rows)
    # Holm within the 8 primary tests
    order = np.argsort(tab.permutation_p.to_numpy())
    m = len(tab)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * tab.permutation_p.iloc[idx])
        running = max(running, val)
        adj[idx] = running
    # Holm should be monotone from the smallest p; the loop above applies the step-down if we walk from smallest.
    tab["holm_p"] = adj
    # direction consistency
    wide = tab.pivot(index="predictor", columns="dataset", values="spearman")
    tab.to_csv(RES / "LOCAL_PREDICTOR_TESTS.csv", index=False)
    wide.to_csv(RES / "LOCAL_PREDICTOR_DIRECTION.csv")
    # cases
    cases = []
    for ds in ("OULAD", "KDD"):
        sub = units[units.dataset == ds].sort_values("alteration_frequency", ascending=False)
        pick = pd.concat([sub.head(1), sub[np.isclose(sub.alteration_frequency, 0)].head(1)])
        cases.append(pick)
    pd.concat(cases).to_csv(RES / "LOCAL_CASE_DIAGNOSTICS.csv", index=False)
    return tab


def matching(master, bank):
    # existing R1 from master finding B plus bank
    base = master[(master.finding == "B") & (master.scenario == "R1") & (master.fraction.isin(FRACTIONS))][
        ["dataset", "fraction", "replicate", "row_share_deleted", "activity_share_deleted",
         "unsuccessful_share_deleted", "zero_engagement_share_deleted", "signed_movement",
         "sum_signed_influence", "abs_influence_share"]
    ].copy()
    base["source"] = "frozen_R1"
    all_bank = pd.concat([base, bank], ignore_index=True)
    exposure_cols = ["row_share_deleted", "activity_share_deleted", "unsuccessful_share_deleted", "zero_engagement_share_deleted"]
    influence_cols = exposure_cols + ["sum_signed_influence", "abs_influence_share"]
    rows = []
    structured = master[(master.finding == "B") & (master.scenario.isin(["R2", "R3"])) & (master.fraction.isin(FRACTIONS))]
    for (ds, frac, scen), sub in structured.groupby(["dataset", "fraction", "scenario"]):
        rand = all_bank[(all_bank.dataset == ds) & np.isclose(all_bank.fraction, frac)]
        R = rand[exposure_cols].to_numpy(dtype=float)
        ymin = R.min(axis=0)
        ymax = R.max(axis=0)
        mu = R.mean(axis=0)
        sd = R.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Rz = (R - mu) / sd
        moves = rand.signed_movement.to_numpy(dtype=float)
        # influence bank
        Ri = rand[influence_cols].to_numpy(dtype=float)
        mui = np.nanmean(Ri, axis=0)
        sdi = np.nanstd(Ri, axis=0)
        sdi[sdi < 1e-12] = 1.0
        Riz = (Ri - mui) / sdi
        outside = 0
        resid_exp = []
        resid_inf = []
        for rec in sub.itertuples(index=False):
            v = np.array([getattr(rec, c) for c in exposure_cols], dtype=float)
            if np.any(v < ymin) or np.any(v > ymax) or not np.all(np.isfinite(v)):
                outside += 1
                continue
            vz = (v - mu) / sd
            dist = np.sqrt(((Rz - vz) ** 2).sum(axis=1))
            nn = np.argpartition(dist, 15)[:15]
            matched = float(np.nanmedian(moves[nn]))
            resid_exp.append(rec.signed_movement - matched)
            vi = np.array([getattr(rec, c) for c in influence_cols], dtype=float)
            if not np.all(np.isfinite(vi)):
                continue
            viz = (vi - mui) / sdi
            disti = np.sqrt(np.nansum((Riz - viz) ** 2, axis=1))
            nni = np.argpartition(disti, 15)[:15]
            matched_i = float(np.nanmedian(moves[nni]))
            resid_inf.append(rec.signed_movement - matched_i)
        n = len(sub)
        rows.append({
            "dataset": ds, "fraction": frac, "scenario": scen, "n_structured": n,
            "n_random_bank": len(rand),
            "n_no_common_support": outside,
            "share_no_common_support": outside / n,
            "n_matched_exposure": len(resid_exp),
            "median_abs_residual_exposure_match": float(np.median(np.abs(resid_exp))) if resid_exp else np.nan,
            "median_abs_residual_exposure_plus_influence": float(np.median(np.abs(resid_inf))) if resid_inf else np.nan,
            "support_status": "NO_COMMON_SUPPORT_FOR_RAW_EXPOSURE_MATCHING" if outside / n > 0.95 else "PARTIAL_OR_ADEQUATE_SUPPORT",
        })
    out = pd.DataFrame(rows)
    out.to_csv(RES / "EXPOSURE_MATCHED_RESIDUALS.csv", index=False)
    return out


def saturation(packs):
    rows = []
    rep = pd.read_parquet(PRIMARY / "primary_replicates.parquet")
    b = rep[(rep.finding == "B") & (rep.scenario.isin(["R1", "R2", "R3"]))]
    agg = b.groupby(["dataset", "scenario", "fraction"]).agg(
        sd_movement=("signed_movement", "std"),
        pool_size=("pool_size", "first"),
        n_deleted=("n_deleted", "first"),
    ).reset_index()
    # jaccard sample
    for name, pack in packs.items():
        n = len(pack["ids"])
        pools = {"R1": np.arange(n), "R2": quintile_pool(np.arange(n), pack["act"]), "R3": np.flatnonzero(pack["unsuc"])}
        for scen, frac in ((s, f) for s in ("R1", "R2", "R3") for f in FRACTIONS):
            sets = [set(draw_removed(name, n, pools, scen, frac, rep).tolist()) for rep in range(0, 40, 1)]
            vals = []
            for i in range(0, 40, 2):
                a, c = sets[i], sets[i + 1]
                inter = len(a & c)
                vals.append(inter / (len(a) + len(c) - inter))
            cell = agg[(agg.dataset == name) & (agg.scenario == scen) & np.isclose(agg.fraction, frac)].iloc[0]
            rows.append({
                "dataset": name, "scenario": scen, "fraction": frac,
                "request_to_pool": float(cell.n_deleted) / float(cell.pool_size),
                "median_pairwise_jaccard_20pairs": float(np.median(vals)),
                "sd_signed_slope_movement": float(cell.sd_movement),
            })
            print("SAT", name, scen, frac, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "POOL_SATURATION.csv", index=False)
    return out


def harvardx_table(master, units):
    rows = []
    for ds in ("OULAD", "KDD", "HX"):
        inf = pd.read_parquet(DEPTH / f"person_influence_{ds}.parquet")
        act = inf.activity.to_numpy(dtype=float)
        act = act[np.isfinite(act)]
        abs_b = np.abs(inf.influence_B.to_numpy(dtype=float))
        finite = abs_b[np.isfinite(abs_b)]
        total = finite.sum()
        order = np.sort(finite)[::-1]
        def share(p):
            k = max(1, int(round(p / 100 * len(order))))
            return float(order[:k].sum() / total) if total else np.nan
        sub = master[(master.dataset == ds) & (master.finding == "B") & (master.scenario == "R2") & np.isclose(master.fraction, 0.2)]
        u = units[units.dataset == ds] if units is not None and len(units) else pd.DataFrame()
        rows.append({
            "dataset": ds,
            "persons": int(inf.person.nunique()),
            "share_multi_registration": float(np.mean(inf.nreg > 1)),
            "median_rows_per_person": float(np.median(inf.nreg)),
            "zero_activity_person_share": float(np.mean(act <= 0)),
            "activity_gini": gini(act),
            "activity_top1_share": share_activity(act, 1),
            "activity_top10_share": share_activity(act, 10),
            "low_activity_person_share": float(inf.in_low_activity.mean()),
            "unsuccessful_person_share": float(inf.in_unsuccessful.mean()),
            "slope_influence_gini": gini(finite),
            "slope_influence_top1_share": share(1),
            "slope_influence_top10_share": share(10),
            "median_abs_influence_share_removed_20_r2": float(np.nanmedian(sub.abs_influence_share)),
            "median_signed_influence_removed_20_r2": float(np.nanmedian(sub.sum_signed_influence)),
            "median_signed_slope_movement_20_r2": float(np.nanmedian(sub.signed_movement)),
            "median_activity_share_20_r2": float(np.nanmedian(sub.activity_share_deleted)),
            "median_row_share_20_r2": float(np.nanmedian(sub.row_share_deleted)),
            "local_max_alteration_frequency": float(u.alteration_frequency.max()) if len(u) else np.nan,
            "median_local_decision_margin": float(u.decision_margin.median()) if len(u) else np.nan,
        })
    # registrations vs influence
    reg_rows = []
    for ds in ("OULAD", "KDD", "HX"):
        inf = pd.read_parquet(DEPTH / f"person_influence_{ds}.parquet")
        ok = np.isfinite(inf.influence_B) & np.isfinite(inf.nreg)
        rho = float(spearmanr(inf.nreg[ok], np.abs(inf.influence_B[ok])).statistic)
        reg_rows.append({"dataset": ds, "spearman_nreg_abs_slope_influence": rho, "n": int(ok.sum())})
    pd.DataFrame(rows).to_csv(RES / "HARVARDX_CONTRAST_TABLE.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(RES / "REGISTRATIONS_VS_INFLUENCE.csv", index=False)
    return pd.DataFrame(rows)


def share_activity(act, pct):
    v = np.sort(np.asarray(act, dtype=float))
    v = v[v > 0]
    if len(v) == 0 or v.sum() <= 0:
        return np.nan
    order = v[::-1]
    k = max(1, int(round(pct / 100 * len(order))))
    return float(order[:k].sum() / v.sum())


def main():
    t0 = time.perf_counter()
    print("LOAD", flush=True)
    packs = {"OULAD": load_oulad(), "KDD": load_kdd(), "HX": load_hx()}
    print("LOADED", time.perf_counter() - t0, flush=True)
    master = build_frozen(packs)
    approx_report(master)
    models = run_models(master)
    mechanism_chain(master, models)
    tolerance_and_dose(master)
    units = local_diagnostics(packs)
    local_tests(units)
    harvardx_table(master, units)
    saturation(packs)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
