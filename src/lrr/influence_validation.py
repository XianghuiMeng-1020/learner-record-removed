#!/usr/bin/env python3
"""Stratified exact-refit check of the Family-B one-step influence.

Decision rule, fixed before the refits are summarized:

Support population tail-overlap claims only if, in every dataset:
1. Spearman of absolute approximate vs absolute exact influence on the
   full validation sample is at least 0.95;
2. the same Spearman inside the predicted top 10 percent stratum is at
   least 0.90;
3. sign agreement is at least 0.95;
4. at least 80 percent of the predicted top 1 percent sample have exact
   absolute influence above the 90th percentile of the middle-and-low sample.

If rule 2 fails, top-1 percent overlap is not a principal claim.
If rule 4 fails, high-influence enrichment is not a principal claim.
Family A is exact and is not refit here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

from lrr.paths import DEPTH as INF, VALIDATION as OUT  # noqa: E402
from lrr.primary import load_hx, load_kdd, load_oulad  # noqa: E402
from lrr.design import DS  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
_CLF = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=200)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def sklearn_slope(x, y):
    y = np.asarray(y)
    if len(y) < 50 or np.unique(y).size < 2:
        return np.nan
    _CLF.fit(np.asarray(x, dtype=float).reshape(-1, 1), y)
    return float(_CLF.coef_.ravel()[0])


def take_stratum(rng, idx, n, signed):
    """Up to n indices, balanced by sign when both signs exist."""
    if len(idx) == 0 or n <= 0:
        return np.array([], dtype=int)
    pos = idx[signed[idx] > 0]
    neg = idx[signed[idx] < 0]
    zero = idx[signed[idx] == 0]
    n = min(n, len(idx))
    if len(pos) == 0 or len(neg) == 0:
        return rng.choice(idx, size=n, replace=False)
    n_pos = min(len(pos), max(1, n // 2))
    n_neg = min(len(neg), n - n_pos)
    if n_pos + n_neg < n:
        n_pos = min(len(pos), n - n_neg)
    chosen = []
    if n_pos:
        chosen.append(rng.choice(pos, size=n_pos, replace=False))
    if n_neg:
        chosen.append(rng.choice(neg, size=n_neg, replace=False))
    got = np.concatenate(chosen) if chosen else np.array([], dtype=int)
    if len(got) < n:
        rest = np.setdiff1d(idx, got, assume_unique=False)
        extra_n = min(n - len(got), len(rest))
        if extra_n:
            extra = rng.choice(rest, size=extra_n, replace=False)
            got = np.concatenate([got, extra])
    if len(zero) and len(got) < n:
        pass
    return got


def select_people(df, rng):
    finite = df["influence_B"].to_numpy(dtype=float)
    ok = np.isfinite(finite)
    persons = df.loc[ok, "person"].to_numpy()
    signed = df.loc[ok, "influence_B"].to_numpy(dtype=float)
    abs_v = np.abs(signed)
    order = np.argsort(-abs_v)
    n = len(order)
    k1 = max(1, int(round(0.01 * n)))
    k5 = max(k1 + 1, int(round(0.05 * n)))
    k10 = max(k5 + 1, int(round(0.10 * n)))
    bands = {
        "top1": order[:k1],
        "top5_not_top1": order[k1:k5],
        "top10_not_top5": order[k5:k10],
        "middle": order[int(0.45 * n): int(0.55 * n)],
        "low": order[int(0.90 * n):],
    }
    quotas = {
        "top1": 25,
        "top5_not_top1": 20,
        "top10_not_top5": 20,
        "middle": 15,
        "low": 20,
    }
    rows = []
    for band, local_idx in bands.items():
        chosen_local = take_stratum(rng, local_idx, quotas[band], signed)
        for loc in chosen_local:
            rows.append({
                "person": int(persons[loc]),
                "stratum": band,
                "approx_influence_B": float(signed[loc]),
                "population_abs_rank": int(np.flatnonzero(order == loc)[0] + 1),
                "population_n": n,
            })
    return pd.DataFrame(rows)


def jaccard(a, b):
    if not a and not b:
        return np.nan
    return len(a & b) / len(a | b)


def summarize(name, sample, exact, approx):
    sample = sample.copy()
    sample["exact_influence_B"] = exact
    sample["approx_used"] = approx
    ok = np.isfinite(sample.exact_influence_B) & np.isfinite(sample.approx_influence_B)
    s = sample.loc[ok]
    a = s.approx_influence_B.to_numpy()
    e = s.exact_influence_B.to_numpy()
    err = np.abs(a - e)
    sign_ok = np.sign(a) == np.sign(e)
    # zeros: sign 0 matches only 0
    def rho(x, y):
        if len(x) < 5 or np.unique(x).size < 2 or np.unique(y).size < 2:
            return np.nan
        return float(spearmanr(x, y).statistic)
    def pr(x, y):
        if len(x) < 5 or np.unique(x).size < 2 or np.unique(y).size < 2:
            return np.nan
        return float(pearsonr(x, y).statistic)
    tail = s[s.stratum.isin(["top1", "top5_not_top1", "top10_not_top5"])]
    top1 = s[s.stratum == "top1"]
    body = s[s.stratum.isin(["middle", "low"])]
    body_p90 = float(np.percentile(np.abs(body.exact_influence_B), 90)) if len(body) else np.nan
    top1_above = float(np.mean(np.abs(top1.exact_influence_B) > body_p90)) if len(top1) and np.isfinite(body_p90) else np.nan
    # overlap of approximate vs exact tails inside this validation sample
    overlaps = {}
    abs_a = np.abs(a)
    abs_e = np.abs(e)
    ids = s.person.to_numpy()
    for pct, key in ((1, "top1"), (5, "top5"), (10, "top10")):
        k = max(1, int(round(pct / 100 * len(s))))
        pred = set(ids[np.argsort(-abs_a)[:k]].tolist())
        truth = set(ids[np.argsort(-abs_e)[:k]].tolist())
        overlaps[key] = jaccard(pred, truth)
        overlaps[key + "_k"] = k
    row = {
        "dataset": name,
        "n_validation": int(len(s)),
        "spearman_signed": rho(a, e),
        "spearman_absolute": rho(np.abs(a), np.abs(e)),
        "pearson_signed": pr(a, e),
        "pearson_absolute": pr(np.abs(a), np.abs(e)),
        "median_abs_error": float(np.median(err)),
        "p95_abs_error": float(np.percentile(err, 95)),
        "max_abs_error": float(np.max(err)),
        "sign_agreement": float(np.mean(sign_ok)),
        "spearman_abs_within_predicted_top10": rho(np.abs(tail.approx_influence_B), np.abs(tail.exact_influence_B)),
        "spearman_abs_within_predicted_top1": rho(np.abs(top1.approx_influence_B), np.abs(top1.exact_influence_B)),
        "n_predicted_top1": int(len(top1)),
        "share_predicted_top1_above_body_p90": top1_above,
        "jaccard_top1_within_validation": overlaps["top1"],
        "jaccard_top5_within_validation": overlaps["top5"],
        "jaccard_top10_within_validation": overlaps["top10"],
        "validation_top10_k": overlaps["top10_k"],
    }
    rule2 = row["spearman_abs_within_predicted_top10"] >= 0.90 if np.isfinite(row["spearman_abs_within_predicted_top10"]) else False
    rule4 = row["share_predicted_top1_above_body_p90"] >= 0.80 if np.isfinite(row["share_predicted_top1_above_body_p90"]) else False
    row["supports_tail_overlap"] = bool(
        row["spearman_absolute"] >= 0.95 and rule2 and row["sign_agreement"] >= 0.95 and rule4
    )
    row["supports_top1_overlap"] = bool(row["supports_tail_overlap"] and (
        row["spearman_abs_within_predicted_top1"] >= 0.80 if np.isfinite(row["spearman_abs_within_predicted_top1"]) else False
    ))
    return row, sample


def main():
    loaders = {"OULAD": load_oulad, "KDD": load_kdd, "HX": load_hx}
    summaries = []
    details = []
    for name, loader in loaders.items():
        print("LOAD", name, flush=True)
        pack = loader()
        inf = pd.read_parquet(INF / f"person_influence_{name}.parquet")
        rng = np.random.default_rng(20260925 + 17000 + DS[name])
        sample = select_people(inf, rng)
        x = pack["cohort_x"]
        y = pack["cohort_y"]
        person = pack["cohort_p"]
        _CLF.fit(np.asarray(x, dtype=float).reshape(-1, 1), np.asarray(y))
        beta = float(_CLF.coef_.ravel()[0])
        exact = []
        for i, pid in enumerate(sample.person.to_numpy()):
            keep = person != pid
            est = sklearn_slope(x[keep], y[keep])
            exact.append(est - beta if np.isfinite(est) else np.nan)
            if i % 20 == 0:
                print(name, "REFIT", i, flush=True)
        row, detail = summarize(name, sample, np.asarray(exact, dtype=float), sample.approx_influence_B.to_numpy())
        row["baseline_slope"] = beta
        summaries.append(row)
        detail["dataset"] = name
        details.append(detail)
        print(name, row, flush=True)
    pd.DataFrame(summaries).to_csv(OUT / "influence_tail_validation.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(OUT / "influence_tail_validation_persons.csv", index=False)
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
