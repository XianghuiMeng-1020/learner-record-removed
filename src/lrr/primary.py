#!/usr/bin/env python3
"""Dataset loaders, baseline estimates, and the primary deletion simulation."""

from __future__ import annotations

import io
import math
import zipfile

import numpy as np
import pandas as pd

from lrr.design import (  # noqa: E402
    BASE,
    DS,
    FRACTIONS,
    LOG110,
    N_PATH,
    N_REP,
    OUT,
    crit_tol,
    quintile_pool,
    sklearn_slope,
    seed_for,
    status_of,
)

from lrr import oulad_build  # noqa: E402
from lrr.paths import HX_FILE, RAW_KDD  # noqa: E402


def load_oulad():
    frame, persons, meta = oulad_build.build()
    frame = frame.reset_index(drop=True)
    ids = persons.index.to_numpy()
    code = {int(i): k for k, i in enumerate(ids)}
    frame["p"] = frame["id_student"].map(lambda x: code[int(x)]).to_numpy()
    n = len(ids)
    rows = len(frame)
    p = frame["p"].to_numpy()
    nreg = np.bincount(p, minlength=n).astype(float)
    z = np.bincount(p, weights=(frame["early_clicks"].to_numpy() == 0), minlength=n).astype(float)
    s03 = np.bincount(p, weights=frame["clicks_w03"].to_numpy(), minlength=n).astype(float)
    s811 = np.bincount(p, weights=frame["clicks_w811"].to_numpy(), minlength=n).astype(float)
    ymask = (frame["disability"] == "Y").to_numpy()
    nmask = (frame["disability"] == "N").to_numpy()
    ny = np.bincount(p, weights=ymask, minlength=n).astype(float)
    nn = np.bincount(p, weights=nmask, minlength=n).astype(float)
    sy = np.bincount(p, weights=ymask * frame["nonpart"].to_numpy(), minlength=n).astype(float)
    sn = np.bincount(p, weights=nmask * frame["nonpart"].to_numpy(), minlength=n).astype(float)
    cohort = frame.loc[frame["enrolled_day27"]].copy()
    act = persons["early_mean"].to_numpy()
    unsuc = persons["any_unsuc"].to_numpy().astype(bool)
    # local keys
    frame["loc"] = frame["code_module"].astype(str) + "|" + frame["code_presentation"].astype(str)
    return {
        "name": "OULAD",
        "ids": ids,
        "nreg": nreg,
        "z": z,
        "s03": s03,
        "s811": s811,
        "ny": ny,
        "nn": nn,
        "sy": sy,
        "sn": sn,
        "act": act,
        "unsuc": unsuc,
        "frame": frame,
        "cohort_p": cohort["p"].to_numpy(),
        "cohort_x": np.log2(1 + cohort["early_clicks"].to_numpy()),
        "cohort_y": cohort["y_unsuc"].to_numpy().astype(float),
        "locs": frame["loc"].to_numpy(),
        "meta": meta,
        "rows": rows,
    }


def load_kdd():
    base = RAW_KDD
    enr = pd.read_csv(base / "enrollment_train.csv")
    truth = pd.read_csv(base / "truth_train.csv", header=None, names=["enrollment_id", "dropout"])
    dates = pd.read_csv(base / "date.csv")
    enr = enr.merge(truth, on="enrollment_id").merge(dates, on="course_id")
    enr["start"] = pd.to_datetime(enr["from"])
    # stream counts
    from collections import defaultdict
    c013 = defaultdict(int)
    c1529 = defaultdict(int)
    start_map = dict(zip(enr["enrollment_id"].astype(str), enr["start"]))
    with zipfile.ZipFile(base / "train.zip") as archive, archive.open("train/log_train.csv") as raw:
        stream = io.TextIOWrapper(raw, encoding="utf-8", newline=None)
        stream.readline()
        for line in stream:
            eid, t, _rest = line.split(",", 2)
            st = start_map.get(eid)
            if st is None:
                continue
            day = (pd.Timestamp(t[:10]) - st).days
            if 0 <= day <= 13:
                c013[eid] += 1
            elif 15 <= day <= 29:
                c1529[eid] += 1
    enr["a013"] = enr["enrollment_id"].astype(str).map(lambda x: c013.get(x, 0)).astype(float)
    enr["a1529"] = enr["enrollment_id"].astype(str).map(lambda x: c1529.get(x, 0)).astype(float)
    users = enr["username"].drop_duplicates().to_numpy()
    code = {u: i for i, u in enumerate(users)}
    enr["p"] = enr["username"].map(code).to_numpy()
    n = len(users)
    p = enr["p"].to_numpy()
    nreg = np.bincount(p, minlength=n).astype(float)
    z = np.bincount(p, weights=(enr["a013"].to_numpy() == 0), minlength=n).astype(float)
    s_early = np.bincount(p, weights=enr["a013"].to_numpy(), minlength=n).astype(float)
    s_late = np.bincount(p, weights=enr["a1529"].to_numpy(), minlength=n).astype(float)
    act = s_early / np.maximum(nreg, 1)
    unsuc = np.bincount(p, weights=(enr["dropout"].to_numpy() == 1), minlength=n) > 0
    return {
        "name": "KDD",
        "ids": users,
        "nreg": nreg,
        "z": z,
        "s_early": s_early,
        "s_late": s_late,
        "act": act,
        "unsuc": unsuc,
        "enr": enr,
        "cohort_p": p,
        "cohort_x": np.log2(1 + enr["a013"].to_numpy()),
        "cohort_y": (enr["dropout"].to_numpy() == 1).astype(float),
        "locs": enr["course_id"].to_numpy(),
        "rows": len(enr),
    }


def load_hx():
    path = HX_FILE
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    users = df["userid_DI"].drop_duplicates().to_numpy()
    code = {u: i for i, u in enumerate(users)}
    df["p"] = df["userid_DI"].map(code)
    viewed0 = (df["viewed"] == "0").to_numpy()
    nev = pd.to_numeric(df["nevents"].replace({"": np.nan, "NA": np.nan}), errors="coerce").to_numpy()
    use_b = ~((df["viewed"] == "1").to_numpy() & ~np.isfinite(nev))
    nev_filled = nev.copy()
    nev_filled[viewed0] = 0.0
    cert0 = (df["certified"] == "0").to_numpy()
    gender = df["gender"].to_numpy()
    n = len(users)
    p = df["p"].to_numpy()
    nreg = np.bincount(p, minlength=n).astype(float)
    z = np.bincount(p, weights=viewed0, minlength=n).astype(float)
    # activity for pool: mean nevents, blank->0 only if viewed 0; drop viewed1-blank courses
    w = use_b.astype(float)
    nev_for_mean = np.where(use_b, np.nan_to_num(nev_filled, nan=0.0), 0.0)
    sum_act = np.bincount(p, weights=nev_for_mean * w, minlength=n).astype(float)
    cnt_act = np.bincount(p, weights=w, minlength=n).astype(float)
    act = np.divide(sum_act, cnt_act, out=np.full(n, np.nan), where=cnt_act > 0)
    unsuc = np.bincount(p, weights=cert0, minlength=n) > 0
    mf = np.isin(gender, ["m", "f"])
    is_f = gender == "f"
    is_m = gender == "m"
    nf = np.bincount(p, weights=is_f, minlength=n).astype(float)
    nm = np.bincount(p, weights=is_m, minlength=n).astype(float)
    sf = np.bincount(p, weights=is_f & cert0, minlength=n).astype(float)
    sm = np.bincount(p, weights=is_m & cert0, minlength=n).astype(float)
    b_rows = np.where(use_b)[0]
    return {
        "name": "HX",
        "ids": users,
        "nreg": nreg,
        "z": z,
        "act": act,
        "unsuc": unsuc,
        "df": df,
        "nf": nf,
        "nm": nm,
        "sf": sf,
        "sm": sm,
        "cohort_p": p[b_rows],
        "cohort_x": np.log2(1 + np.nan_to_num(nev_filled[b_rows], nan=0.0)),
        "cohort_y": cert0[b_rows].astype(float),
        "locs": df["course_id"].to_numpy(),
        "rows": len(df),
        "n_f": int(is_f.sum()),
        "n_m": int(is_m.sum()),
        "n_omit": int((~mf).sum()),
    }


def est_counts(pack, keep_mask, kind):
    if kind == "A":
        n = pack["nreg"][keep_mask].sum()
        if n < 50:
            return np.nan
        return float(pack["z"][keep_mask].sum() / n)
    if kind == "F2":
        n = pack["nreg"][keep_mask].sum()
        if n < 50:
            return np.nan
        mu_e = pack["s03"][keep_mask].sum() / n / 4.0
        mu_m = pack["s811"][keep_mask].sum() / n / 4.0
        if mu_e <= 0 or mu_m <= 0:
            return np.nan
        return float(math.log(mu_m / mu_e))
    if kind == "F3":
        ny = pack["ny"][keep_mask].sum()
        nn = pack["nn"][keep_mask].sum()
        if ny < 50 or nn < 50:
            return np.nan
        return float(pack["sy"][keep_mask].sum() / ny - pack["sn"][keep_mask].sum() / nn)
    if kind == "KR":
        n = pack["nreg"][keep_mask].sum()
        if n < 50:
            return np.nan
        mu_e = pack["s_early"][keep_mask].sum() / n
        mu_l = pack["s_late"][keep_mask].sum() / n
        if mu_e <= 0 or mu_l <= 0:
            return np.nan
        return float(math.log(mu_l / mu_e))
    if kind == "HG":
        nf = pack["nf"][keep_mask].sum()
        nm = pack["nm"][keep_mask].sum()
        if nf < 50 or nm < 50:
            return np.nan
        return float(pack["sf"][keep_mask].sum() / nf - pack["sm"][keep_mask].sum() / nm)
    return np.nan


def est_logit(pack, keep_person):
    m = keep_person[pack["cohort_p"]]
    if int(m.sum()) < 50:
        return np.nan
    return sklearn_slope(pack["cohort_x"][m], pack["cohort_y"][m])


def findings_for(name):
    if name == "OULAD":
        return [("A", "prop", 0.02), ("B", "log", LOG110), ("F2", "log", LOG110), ("F3", "log", 0.02)]
    if name == "KDD":
        return [("A", "prop", 0.02), ("B", "log", LOG110), ("KR", "log", LOG110)]
    return [("A", "prop", 0.02), ("B", "log", LOG110), ("HG", "log", 0.02)]


def one_estimate(pack, keep, kind):
    if kind == "B":
        return est_logit(pack, keep)
    return est_counts(pack, keep, kind)


def main():
    print("LOAD", flush=True)
    packs = {"OULAD": load_oulad(), "KDD": load_kdd(), "HX": load_hx()}
    # sklearn check on OULAD B baseline
    op = packs["OULAD"]
    sk = sklearn_slope(op["cohort_x"], op["cohort_y"])
    print("SLOPE_CHECK", sk, flush=True)
    if not np.isfinite(sk) or abs(sk - (-0.25540310619453693)) > 1e-8:
        raise SystemExit("OULAD slope does not match the frozen estimator")
    baselines = {}
    base_rows = []
    full = {}
    for name, pack in packs.items():
        keep = np.ones(len(pack["ids"]), dtype=bool)
        full[name] = keep
        for kind, scale, bound in findings_for(name):
            est = one_estimate(pack, keep, kind)
            baselines[(name, kind)] = est
            base_rows.append({"dataset": name, "finding": kind, "estimate": est, "n_persons": int(len(pack["ids"])), "n_rows": int(pack["rows"])})
            print("BASE", name, kind, est, flush=True)
    pd.DataFrame(base_rows).to_csv(OUT / "baseline_point.csv", index=False)
    # deletion
    records = []
    for name, pack in packs.items():
        ids = pack["ids"]
        n = len(ids)
        pool_r2 = quintile_pool(np.arange(n), pack["act"])
        pool_r3 = np.flatnonzero(pack["unsuc"])
        pools = {"R1": np.arange(n), "R2": pool_r2, "R3": pool_r3}
        print(name, "pools", {k: len(v) for k, v in pools.items()}, flush=True)
        for scen, pool in pools.items():
            for frac in FRACTIONS:
                n_req = int(round(frac * n))
                exhausted = n_req > len(pool)
                take = min(n_req, len(pool))
                for rep in range(N_REP):
                    rng = np.random.default_rng(seed_for(name, scen, frac, rep))
                    removed = rng.choice(pool, size=take, replace=False)
                    keep = np.ones(n, dtype=bool)
                    keep[removed] = False
                    for kind, scale, bound in findings_for(name):
                        er = one_estimate(pack, keep, kind)
                        e0 = baselines[(name, kind)]
                        lab = status_of("prop" if scale == "prop" else "contrast", e0, er, bound)
                        records.append((name, kind, scen, frac, rep, int(take), take / n, len(pool), exhausted, e0, er, er - e0 if np.isfinite(er) else np.nan, abs(er - e0) if np.isfinite(er) else np.nan, lab, crit_tol(e0, er, lab)))
                print(name, scen, frac, "done", flush=True)
        for path in range(N_PATH):
            rng = np.random.default_rng(BASE + 100000 * DS[name] + 1000 * 3 + path)
            perm = rng.permutation(n)
            for frac in FRACTIONS:
                n_req = int(round(frac * n))
                removed = perm[:n_req]
                keep = np.ones(n, dtype=bool)
                keep[removed] = False
                for kind, scale, bound in findings_for(name):
                    er = one_estimate(pack, keep, kind)
                    e0 = baselines[(name, kind)]
                    lab = status_of("prop" if scale == "prop" else "contrast", e0, er, bound)
                    records.append((name, kind, "R4", frac, path, n_req, n_req / n, n, False, e0, er, er - e0 if np.isfinite(er) else np.nan, abs(er - e0) if np.isfinite(er) else np.nan, lab, crit_tol(e0, er, lab)))
            if path % 20 == 0:
                print(name, "R4", path, flush=True)
    cols = ["dataset","finding","scenario","fraction","replicate","n_deleted","realized_fraction","pool_size","pool_exhausted","baseline","estimate","signed_movement","absolute_movement","status","critical_tolerance"]
    df = pd.DataFrame.from_records(records, columns=cols)
    df.to_parquet(OUT / "primary_replicates.parquet", index=False)
    print("WROTE", len(df), flush=True)


if __name__ == "__main__":
    main()
