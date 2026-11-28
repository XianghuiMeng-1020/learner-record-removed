#!/usr/bin/env python3
"""HarvardX Rule B supplementary grid, local courses, matching and influence validation.

Rule A (historical implementation) is spot-checked against the frozen Rule A replicates in
``reference/historical_rule_a``. Writes under ``results/supplement/hx_rule_b/``.
"""
from __future__ import annotations

import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lrr.mechanism import seed_bank, seed_posthoc  # noqa: E402
from lrr.paths import HX_FILE, REFERENCE_RULE_A, SUPPLEMENT  # noqa: E402
from lrr.design import (  # noqa: E402
    BASE,
    FRACTIONS,
    LOG110,
    contrast_label,
    quintile_pool,
    seed_for,
)

OUT = SUPPLEMENT / "hx_rule_b"
OUT.mkdir(parents=True, exist_ok=True)
POSTHOC = [0.03, 0.04, 0.075, 0.15]
N_WORKERS = 8

_X = _Y = _P = None
_N = 0
_CLF = None


def _init(x, y, person, n_persons):
    global _X, _Y, _P, _N, _CLF
    warnings.filterwarnings("ignore")
    _X = np.asarray(x, dtype=float)
    _Y = np.asarray(y, dtype=float)
    _P = np.asarray(person)
    _N = int(n_persons)
    _CLF = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)


def _fit_removed(removed):
    dead = np.zeros(_N, dtype=bool)
    removed = np.asarray(removed, dtype=int)
    if len(removed):
        dead[removed] = True
    keep = ~dead[_P]
    y = _Y[keep]
    if len(y) < 50 or np.unique(y).size < 2:
        return np.nan
    _CLF.fit(_X[keep].reshape(-1, 1), y)
    return float(_CLF.coef_.ravel()[0])


def fit_many(x, y, person, removed_list, n_persons):
    if not removed_list:
        return np.array([])
    with ProcessPoolExecutor(
        max_workers=N_WORKERS, initializer=_init, initargs=(x, y, person, n_persons)
    ) as ex:
        return np.array(list(ex.map(_fit_removed, removed_list, chunksize=8)), dtype=float)


def draws(pool, scen, frac, n_persons, n_rep=400, kind="primary"):
    pool = np.asarray(pool)
    n_req = int(round(frac * n_persons))
    take = min(n_req, len(pool))
    out = []
    for rep in range(n_rep):
        if kind == "primary":
            seed = seed_for("HX", scen, frac, rep)
        elif kind == "posthoc":
            seed = seed_posthoc("HX", scen, frac, rep)
        else:
            seed = seed_bank("HX", frac, rep)
        rng = np.random.default_rng(seed)
        out.append(rng.choice(pool, size=take, replace=False))
    return out


def share_removed(values, removed, total):
    if total <= 0:
        return np.nan
    return float(values[removed].sum() / total)


def one_step(x, y, person, n_persons):
    clf = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(np.asarray(x, dtype=float).reshape(-1, 1), np.asarray(y))
    beta0 = float(clf.intercept_.ravel()[0])
    beta1 = float(clf.coef_.ravel()[0])
    xx = np.asarray(x, dtype=float)
    yy = np.asarray(y, dtype=float)
    eta = np.clip(beta0 + beta1 * xx, -30, 30)
    pr = 1 / (1 + np.exp(-eta))
    w = pr * (1 - pr)
    r = yy - pr
    a00, a01, a11 = float(w.sum()), float((w * xx).sum()), float((w * xx * xx).sum())
    c00 = np.bincount(person, weights=w, minlength=n_persons)
    c01 = np.bincount(person, weights=w * xx, minlength=n_persons)
    c11 = np.bincount(person, weights=w * xx * xx, minlength=n_persons)
    s0 = np.bincount(person, weights=r, minlength=n_persons)
    s1 = np.bincount(person, weights=r * xx, minlength=n_persons)
    det = (a00 - c00) * (a11 - c11) - (a01 - c01) ** 2
    ok = (c00 > 0) & (np.abs(det) > 1e-14)
    d1 = np.full(n_persons, np.nan)
    d1[ok] = -((-(a01 - c01)[ok] * s0[ok] + (a00 - c00)[ok] * s1[ok]) / det[ok])
    return beta1, d1


def summarize_moves(signed, baseline, random_abs=None):
    signed = np.asarray(signed, dtype=float)
    abs_m = np.abs(signed)
    labels = [contrast_label(baseline, baseline + s, LOG110) if np.isfinite(s) else "UNRESOLVED" for s in signed]
    def freq(name):
        return float(np.mean([lab == name for lab in labels])) if labels else np.nan
    out = {
        "n": int(len(signed)),
        "median_signed": float(np.nanmedian(signed)),
        "median_abs": float(np.nanmedian(abs_m)),
        "min_abs": float(np.nanmin(abs_m)),
        "max_abs": float(np.nanmax(abs_m)),
        "p05_abs": float(np.nanpercentile(abs_m, 5)),
        "p95_abs": float(np.nanpercentile(abs_m, 95)),
        "sd_signed_population": float(np.nanstd(signed, ddof=0)),
        "sd_signed_sample": float(np.nanstd(signed, ddof=1)),
        "movement_over_log110": float(np.nanmedian(abs_m) / LOG110),
        "n_nonfinite": int(np.sum(~np.isfinite(signed))),
        "altered_log110": freq("ALTERED"),
        "preserved_log110": freq("PRESERVED"),
        "preserved_null_log110": freq("PRESERVED_NULL"),
        "reversed_log110": freq("REVERSED"),
        "unresolved_log110": freq("UNRESOLVED"),
    }
    for mult, key in ((1.02, "102"), (1.05, "105"), (1.10, "110")):
        bound = math.log(mult)
        labs = [contrast_label(baseline, baseline + s, bound) if np.isfinite(s) else "UNRESOLVED" for s in signed]
        out[f"altered_log{key}"] = float(np.mean([lab == "ALTERED" for lab in labs]))
    if random_abs is not None:
        rabs = np.asarray(random_abs, dtype=float)
        rabs = rabs[np.isfinite(rabs)]
        s_med = out["median_abs"]
        n_less = int(np.sum(rabs < s_med))
        n_tie = int(np.sum(np.isclose(rabs, s_med)))
        out["empirical_percentile"] = 100.0 * (n_less + 0.5 * n_tie) / len(rabs)
        out["random_median_abs"] = float(np.median(rabs))
        out["random_max_abs"] = float(np.max(rabs))
        out["amplification"] = s_med / out["random_median_abs"] if out["random_median_abs"] else np.nan
        out["n_structured_above_max_random"] = int(np.sum(abs_m > out["random_max_abs"]))
    return out


def main():
    warnings.filterwarnings("ignore")
    path = HX_FILE
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    users = df["userid_DI"].drop_duplicates().to_numpy()
    code = {u: i for i, u in enumerate(users)}
    p = df["userid_DI"].map(code).to_numpy()
    n = len(users)
    viewed0 = df["viewed"].eq("0").to_numpy()
    viewed1 = df["viewed"].eq("1").to_numpy()
    nev = pd.to_numeric(df["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce").to_numpy()
    blank = ~np.isfinite(nev)
    use = ~(viewed1 & blank)
    cert0 = df["certified"].eq("0").to_numpy()
    course = df["course_id"].to_numpy()
    nev_a = nev.copy()
    nev_a[viewed0] = 0.0
    nev_b = nev.copy()
    nev_b[viewed0 & blank] = 0.0
    def person_mean(filled):
        mass = np.where(use, np.nan_to_num(filled, nan=0.0), 0.0)
        w = use.astype(float)
        s = np.bincount(p, weights=mass * w, minlength=n)
        c = np.bincount(p, weights=w, minlength=n)
        act = np.divide(s, c, out=np.full(n, np.nan), where=c > 0)
        return act, np.bincount(p, weights=mass, minlength=n)
    act_a, mass_a = person_mean(nev_a)
    act_b, mass_b = person_mean(nev_b)
    raw = np.where(np.isfinite(nev), nev, 0.0)
    raw_person = np.bincount(p, weights=raw, minlength=n)
    nreg = np.bincount(p, minlength=n).astype(float)
    zero = np.bincount(p, weights=viewed0.astype(float), minlength=n)
    uns_rows = np.bincount(p, weights=cert0.astype(float), minlength=n)
    uns_person = uns_rows > 0
    pool_a = quintile_pool(np.arange(n), act_a)
    pool_b = quintile_pool(np.arange(n), act_b)
    sa, sb = set(pool_a.tolist()), set(pool_b.tolist())
    zero_a = int(np.sum(np.isfinite(act_a) & (act_a == 0)))
    zero_b = int(np.sum(np.isfinite(act_b) & (act_b == 0)))
    b_rows = np.where(use)[0]
    cohort_p = p[b_rows]
    y = cert0[b_rows].astype(float)
    x_a = np.log2(1 + np.nan_to_num(nev_a[b_rows], nan=0.0))
    x_b = np.log2(1 + np.nan_to_num(nev_b[b_rows], nan=0.0))
    courses = course[b_rows]
    print("FITTING baselines", flush=True)
    beta_a, infl_a = one_step(x_a, y, cohort_p, n)
    beta_b, infl_b = one_step(x_b, y, cohort_p, n)
    def pool_share(infl, pool):
        vals = infl[pool]
        fin = vals[np.isfinite(vals)]
        tot = np.abs(infl[np.isfinite(infl)]).sum()
        return float(np.abs(fin).sum() / tot) if tot else np.nan
    pools = {
        "rule_A_pool": int(len(pool_a)),
        "rule_B_pool": int(len(pool_b)),
        "intersection": int(len(sa & sb)),
        "union": int(len(sa | sb)),
        "jaccard": len(sa & sb) / len(sa | sb),
        "only_A": int(len(sa - sb)),
        "only_B": int(len(sb - sa)),
        "zero_activity_persons_A": zero_a,
        "zero_activity_persons_B": zero_b,
        "unsuccessful_persons": int(uns_person.sum()),
        "baseline_A": beta_a,
        "baseline_B": beta_b,
        "slope_rows": int(len(y)),
        "slope_unsuccessful": int(y.sum()),
        "influence_pool_A": pool_share(infl_a, pool_a),
        "influence_pool_B": pool_share(infl_b, pool_b),
        "engagement": float(zero.sum() / nreg.sum()),
    }
    print("POOLS", pools, flush=True)
    # Rule A spot check against frozen draw
    frozen = pd.read_parquet(REFERENCE_RULE_A / "primary" / "primary_replicates.parquet")
    cell = frozen[(frozen.dataset == "HX") & (frozen.finding == "B") & (frozen.scenario == "R2") & np.isclose(frozen.fraction, 0.2) & (frozen.replicate == 0)].iloc[0]
    removed0 = draws(pool_a, "R2", 0.2, n, n_rep=1)[0]
    est0 = fit_many(x_a, y, cohort_p, [removed0], n)[0]
    spot = {"frozen_estimate": float(cell.estimate), "fresh_rule_A_estimate": float(est0), "abs_diff": abs(float(cell.estimate) - float(est0))}
    print("SPOT", spot, flush=True)
    (OUT / "rule_a_spotcheck.json").write_text(json.dumps({"pools": pools, "spot": spot}, indent=2))
    if spot["abs_diff"] > 1e-6:
        raise SystemExit("Rule A seed replay does not match the frozen draw")

    def exposure_block(removed_list, mass):
        rows = []
        tot_row, tot_act, tot_zero, tot_uns, tot_raw = nreg.sum(), mass.sum(), zero.sum(), uns_rows.sum(), raw_person.sum()
        for removed in removed_list:
            rows.append({
                "row_share": share_removed(nreg, removed, tot_row),
                "activity_share": share_removed(mass, removed, tot_act),
                "raw_activity_share": share_removed(raw_person, removed, tot_raw),
                "zero_share": share_removed(zero, removed, tot_zero),
                "unsuc_share": share_removed(uns_rows, removed, tot_uns),
                "engagement": float(zero[np.setdiff1d(np.arange(n), removed, assume_unique=False)].sum() / nreg[np.setdiff1d(np.arange(n), removed, assume_unique=False)].sum()) if False else None,
            })
        # engagement from complement without setdiff each time
        for i, removed in enumerate(removed_list):
            keep_rows = nreg.sum() - nreg[removed].sum()
            keep_zero = zero.sum() - zero[removed].sum()
            rows[i]["engagement_after"] = float(keep_zero / keep_rows)
            rows[i].pop("engagement")
        return pd.DataFrame(rows)

    records = []
    # Rule A coefficients stay in the frozen replicates. This loop refits Rule B,
    # the specified blank-only activity rule. Rule A is spot-checked above.
    for rule, x, pool_r2, mass, beta, infl in (
        ("B", x_b, pool_b, mass_b, beta_b, infl_b),
    ):
        pools_s = {"R1": np.arange(n), "R2": pool_r2, "R3": np.flatnonzero(uns_person)}
        for scen in ("R1", "R2", "R3"):
            for frac in FRACTIONS:
                print("PRIMARY", rule, scen, frac, flush=True)
                removed_list = draws(pools_s[scen], scen, frac, n)
                estimates = fit_many(x, y, cohort_p, removed_list, n)
                signed = estimates - beta
                exp = exposure_block(removed_list, mass)
                removed_inf = []
                total_abs = float(np.abs(infl[np.isfinite(infl)]).sum())
                for removed in removed_list:
                    vals = infl[removed]
                    vals = vals[np.isfinite(vals)]
                    removed_inf.append(float(np.abs(vals).sum() / total_abs) if total_abs else np.nan)
                rec = {
                    "rule": rule, "grid": "primary", "scenario": scen, "fraction": frac,
                    "n_requested": int(round(frac * n)),
                    "pool_size": int(len(pools_s[scen])),
                    "requested_to_pool": int(round(frac * n)) / len(pools_s[scen]),
                    "median_row_share": float(exp.row_share.median()),
                    "median_activity_share": float(exp.activity_share.median()),
                    "median_raw_activity_share": float(exp.raw_activity_share.median()),
                    "median_zero_share": float(exp.zero_share.median()),
                    "median_unsuc_share": float(exp.unsuc_share.median()),
                    "median_abs_influence_removed": float(np.nanmedian(removed_inf)),
                    "pool_influence_share": pool_share(infl, pools_s[scen]) if scen != "R1" else pool_share(infl, pools_s[scen]),
                    "baseline": beta,
                    "median_engagement_after": float(exp.engagement_after.median()),
                    "engagement_movement": float(np.median(exp.engagement_after - pools["engagement"])),
                    "engagement_abs_movement": float(np.median(np.abs(exp.engagement_after - pools["engagement"]))),
                    "engagement_altered_0.02": float(np.mean(np.abs(exp.engagement_after - pools["engagement"]) > 0.02)),
                }
                # jaccard of deletion sets vs replicate 0
                s0 = set(removed_list[0].tolist())
                jacs = []
                for removed in removed_list[1:]:
                    s = set(removed.tolist())
                    jacs.append(len(s & s0) / len(s | s0))
                rec["median_jaccard_vs_rep0"] = float(np.median(jacs))
                rec.update({f"move_{k}": v for k, v in summarize_moves(signed, beta).items()})
                records.append(rec)
                pd.DataFrame({
                    "rule": rule, "scenario": scen, "fraction": frac, "replicate": np.arange(400),
                    "estimate": estimates, "signed_movement": signed,
                }).to_csv(OUT / f"draws_{rule}_{scen}_{frac}.csv", index=False)
        # posthoc slopes
        for scen in ("R1", "R2", "R3"):
            for frac in POSTHOC:
                print("POSTHOC", rule, scen, frac, flush=True)
                removed_list = draws(pools_s[scen], scen, frac, n, kind="posthoc")
                estimates = fit_many(x, y, cohort_p, removed_list, n)
                signed = estimates - beta
                exp = exposure_block(removed_list, mass)
                rec = {
                    "rule": rule, "grid": "posthoc", "scenario": scen, "fraction": frac,
                    "n_requested": int(round(frac * n)), "pool_size": int(len(pools_s[scen])),
                    "median_row_share": float(exp.row_share.median()),
                    "median_activity_share": float(exp.activity_share.median()),
                    "engagement_abs_movement": float(np.median(np.abs(exp.engagement_after - pools["engagement"]))),
                    "engagement_altered_0.02": float(np.mean(np.abs(exp.engagement_after - pools["engagement"]) > 0.02)),
                    "baseline": beta,
                }
                rec.update({f"move_{k}": v for k, v in summarize_moves(signed, beta).items()})
                records.append(rec)
    pd.DataFrame(records).to_csv(OUT / "grid_summary.csv", index=False)

    # Random-relative for 20% R2 uses the Rule-specific R1 draws already saved
    rel_rows = []
    for rule, beta in (("B", beta_b),):
        r2 = pd.read_csv(OUT / f"draws_{rule}_R2_0.2.csv")
        r1 = pd.read_csv(OUT / f"draws_{rule}_R1_0.2.csv")
        sm = summarize_moves(r2.signed_movement, beta, r1.signed_movement.abs())
        sm.update({"rule": rule, "scenario": "R2", "fraction": 0.2})
        # engagement relative
        rel_rows.append(sm)
    pd.DataFrame(rel_rows).to_csv(OUT / "random_relative_20.csv", index=False)

    # Local 20% under both rules, same structured sets as pooled R2
    local_rows = []
    for rule, x, pool_r2, beta in (("B", x_b, pool_b, beta_b),):
        removed_list = draws(pool_r2, "R2", 0.2, n)
        for loc in sorted(set(courses.tolist())):
            m = courses == loc
            print("LOCAL", rule, loc, int(m.sum()), flush=True)
            estimates = fit_many(x[m], y[m], cohort_p[m], removed_list, n)
            base_loc = fit_many(x[m], y[m], cohort_p[m], [np.array([], dtype=int)], n)
            # empty removal is the baseline; _fit_removed on empty keeps everyone
            base = float(base_loc[0])
            signed = estimates - base
            labs = [contrast_label(base, base + s, LOG110) if np.isfinite(s) else "UNRESOLVED" for s in signed]
            local_rows.append({
                "rule": rule, "course": loc, "n_rows": int(m.sum()), "baseline": base,
                "median_signed": float(np.nanmedian(signed)),
                "altered": float(np.mean([z == "ALTERED" for z in labs])),
                "preserved": float(np.mean([z == "PRESERVED" for z in labs])),
                "preserved_null": float(np.mean([z == "PRESERVED_NULL" for z in labs])),
                "reversed": float(np.mean([z == "REVERSED" for z in labs])),
                "unresolved": float(np.mean([z == "UNRESOLVED" for z in labs])),
            })
    pd.DataFrame(local_rows).to_csv(OUT / "local_20.csv", index=False)

    # Extra random bank at 1% for matching under Rule B, and support check at 20% R2
    print("BANK 1%", flush=True)
    bank_removed = []
    for rep in range(400, 2000):
        rng = np.random.default_rng(seed_bank("HX", 0.01, rep))
        bank_removed.append(rng.choice(n, size=int(round(0.01 * n)), replace=False))
    bank_est = fit_many(x_b, y, cohort_p, bank_removed, n)
    primary_r1 = pd.read_csv(OUT / "draws_B_R1_0.01.csv")
    # exposure for bank and for R3 1%
    mass = mass_b
    def exp_one(removed):
        return {
            "row": share_removed(nreg, removed, nreg.sum()),
            "activity": share_removed(mass, removed, mass.sum()),
            "unsuc": share_removed(uns_rows, removed, uns_rows.sum()),
            "zero": share_removed(zero, removed, zero.sum()),
        }
    r3 = draws(np.flatnonzero(uns_person), "R3", 0.01, n)
    r3_est = pd.read_csv(OUT / "draws_B_R3_0.01.csv")
    bank_exp = [exp_one(r) for r in draws(np.arange(n), "R1", 0.01, n) + bank_removed]
    # The primary R1 draws() above is a new draw with same seeds, so it matches draws_B_R1
    struct_exp = [exp_one(r) for r in r3]
    R = np.array([[e["row"], e["activity"], e["unsuc"], e["zero"]] for e in bank_exp])
    ymin, ymax = R.min(0), R.max(0)
    outside = 0
    resid = []
    moves = np.concatenate([primary_r1.signed_movement.to_numpy(), bank_est - beta_b])
    mu, sd = R.mean(0), R.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Rz = (R - mu) / sd
    for i, e in enumerate(struct_exp):
        v = np.array([e["row"], e["activity"], e["unsuc"], e["zero"]])
        if np.any(v < ymin) or np.any(v > ymax):
            outside += 1
            continue
        dist = np.sqrt(((Rz - (v - mu) / sd) ** 2).sum(1))
        nn = np.argpartition(dist, 15)[:15]
        resid.append(float(r3_est.signed_movement.iloc[i] - np.median(moves[nn])))
    match = {
        "n_structured": 400,
        "n_bank": len(moves),
        "n_outside": outside,
        "n_inside": 400 - outside,
        "median_abs_residual_exposure": float(np.median(np.abs(resid))) if resid else None,
    }
    # 20% activity minima
    r1_20 = draws(np.arange(n), "R1", 0.2, n)
    r2_20 = draws(pool_b, "R2", 0.2, n)
    act_r1 = [share_removed(mass_b, r, mass_b.sum()) for r in r1_20]
    act_r2 = [share_removed(mass_b, r, mass_b.sum()) for r in r2_20]
    match["random20_min_operational_activity_share_B"] = float(np.min(act_r1))
    match["low20_max_operational_activity_share_B"] = float(np.max(act_r2))
    match["low20_inside_random_activity_range"] = int(np.sum((np.array(act_r2) >= np.min(act_r1)) & (np.array(act_r2) <= np.max(act_r1))))
    (OUT / "matching_rule_b.json").write_text(json.dumps(match, indent=2))
    print("MATCH", match, flush=True)

    # Rule B influence validation, same quotas and seed, not the Rule A sample
    from lrr.influence_validation import select_people
    inf = pd.DataFrame({"person": np.arange(n), "influence_B": infl_b})
    rng = np.random.default_rng(BASE + 17000 + 2)
    sample = select_people(inf, rng)
    removed_people = [np.array([int(pid)]) for pid in sample.person.to_numpy()]
    print("VALIDATION", len(removed_people), flush=True)
    exact = fit_many(x_b, y, cohort_p, removed_people, n)
    exact_inf = exact - beta_b
    from scipy.stats import spearmanr
    rho = float(spearmanr(np.abs(sample.approx_influence_B), np.abs(exact_inf)).statistic)
    sign = float(np.mean(np.sign(sample.approx_influence_B.to_numpy()) == np.sign(exact_inf)))
    (OUT / "validation_rule_b.json").write_text(json.dumps({
        "n": int(len(sample)), "spearman_absolute": rho, "sign_agreement": sign,
        "strata": sample.stratum.value_counts().to_dict(),
    }, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
