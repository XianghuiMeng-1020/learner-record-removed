<h1 align="center">🗑️ Learner Record Removed</h1>

<p align="center">
  <b>Delete people from a learning-analytics dataset. Which findings survive?</b><br>
  65,000 deletion experiments · 3 public MOOC / LMS datasets · every number reproducible with one command.
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="datasets" src="https://img.shields.io/badge/datasets-OULAD%20%C2%B7%20XuetangX%20%C2%B7%20HarvardX-0072B2">
  <img alt="deletion draws" src="https://img.shields.io/badge/deletion%20draws-65%2C000-E69F00">
  <img alt="exact refits" src="https://img.shields.io/badge/estimator-exact%20refit%20per%20draw-4D4D4D">
  <img alt="reproducibility" src="https://img.shields.io/badge/reference%20tables-66%2F66%20reproduced-2ea44f">
  <img alt="tests" src="https://img.shields.io/badge/tests-9%20passing-2ea44f">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results-at-a-glance">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#data">Data</a> ·
  <a href="#repository-layout">Layout</a>
</p>

---

Saying "we deleted 20 % of learners" does not tell you whether a result still means the same thing afterwards.
This repository removes **people** (all registrations of a person go together) from OULAD, XuetangX and HarvardX,
refits two findings exactly after every deletion, and compares each movement with matched random deletion and with a
tolerance fixed in advance, at pooled and at local (module / course) grain.

## Quick start

```bash
git clone https://github.com/XianghuiMeng-1020/learner-record-removed.git
cd learner-record-removed
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_data.py   # fetches OULAD, checks all three datasets (see Data)
make all                       # all stages, figures, and a check against reference/
```

`make verify` ends with `66/66 reference files reproduced (0 differ, 0 missing)`. Total runtime is about 50 minutes.

## Results at a glance

Baselines (full data) and nominal 20 % deletion from the low-activity pool (median of 400 draws).

| | OULAD | XuetangX | HarvardX |
|---|---:|---:|---:|
| Persons / registrations | 28,785 / 32,593 | 79,186 / 120,542 | 301,609 / 338,223 |
| **A** engagement prevalence (zero early activity) | 0.144 | 0.305 | 0.427 |
| **B** slope of unsuccessful outcome on log2(1 + activity) | -0.255 | -0.286 | -0.878 |
| Low-activity pool (share of persons) | 20.1 % | 26.3 % | 40.7 % |
| Share of recorded activity removed at nominal 20 % | 0.0025 | 0 | 0 |
| Share of zero-engagement rows removed | 0.864 | 0.488 | 0.454 |
| **A** movement (bound 0.02) | 0.120 | 0.122 | 0.137 |
| **A** label, 400 / 400 draws | altered | altered | altered |
| **B** movement (bound log 1.10 = 0.0953) | 0.050 | 0.070 | 0.002 |
| **B** label, 400 / 400 draws | preserved | preserved | preserved |
| **B** movement relative to random deletion | 22 x | 60 x | 0.5 x |

* The nominal percentage is the wrong summary for engagement prevalence: that statistic moves with the deleted
  zero-engagement rows, not with the number of people deleted.
* The pooled slope stays inside `log(1.10)` on all three files, yet on OULAD and XuetangX it moves 22 and 60 times
  the median random movement and its median exceeds all 400 matched random draws. Distance to the boundary,
  not size of movement, sets the label.
* The pooled label and the local labels disagree: at the same 20 % low-activity deletion the slope crosses the bound
  repeatedly (in at least 0.8 of draws) in 3 of 22 OULAD module-presentations and 3 of 39 XuetangX courses, and in
  none of the 5 HarvardX courses.
* Person-level influence from a one-step Newton expression is checked against exact leave-one-person-out refits
  (stratified sample of 100 people per dataset).

### Figures

<p align="center">
  <img src="assets/exposure-and-influence.png" width="760" alt="Exposure removed at 20 percent deletion and slope movement against signed slope influence removed">
</p>
<p align="center"><sub>Top: shares of rows, activity, and zero-engagement rows removed at nominal 20 % deletion. Bottom: slope movement tracks the signed slope influence removed; the low-activity draws sit in a region no random draw reaches.</sub></p>

<p align="center">
  <img src="assets/tolerance.png" width="760" alt="Median movement divided by the tolerance against position versus matched random deletion">
</p>
<p align="center"><sub>Median movement divided by its tolerance (horizontal line = 1) against the position of the structured deletion among matched random deletions.</sub></p>

### HarvardX missing-activity rule

HarvardX leaves `nevents` blank for rows that were never viewed and for some viewed rows. Two readings are compared:

| Rule | Definition | Zero-activity pool | Baseline slope | Low-20 % slope movement |
|---|---|---:|---:|---:|
| **A** (primary) | every row with `viewed = 0` is zero-activity | 122,624 persons | -0.8776 | 0.0016 |
| **B** (stricter) | blank `nevents` is zero only when `viewed = 0` | 80,409 persons | -0.8821 | 0.0022 |

The slope label is *preserved* in 400 of 400 draws under both rules, and the 20 % low-activity movement is
0.023 of the bound under Rule B. None of the 400 low-activity draws falls inside the activity-share range of
Rule B's 2,000-draw random bank, so no raw-exposure matching is possible
.

## How it works

### Study design

| Element | Specification |
|---|---|
| Unit of deletion | person (all registrations of one person) |
| Scenarios | **R1** random · **R2** tie-inclusive bottom activity quintile · **R3** at least one unsuccessful record · **R4** 100 nested random paths |
| Fractions | 1, 2, 5, 10, 20 % of persons (extra grid: 3, 4, 7.5, 15 %) |
| Draws | 400 per cell (seeds from base 20260925; extra grid and 2,000-draw random bank from base 20260927) |
| Findings | **A** share of registrations with zero early activity (bound 0.02) · **B** unpenalised logistic slope (bound log 1.10) |
| Labels | unresolved → preserved-null → altered if exactly one estimate is inside the bound → reversed → preserved → altered; bound is inclusive |
| Estimator | refit on every draw (scikit-learn `LogisticRegression`, no penalty, lbfgs, `max_iter=200`); 50-row floor for any refit |
| Uncertainty | 1,000 person-cluster bootstrap resamples of each baseline |
| Mechanism tests | eight permutation tests with Holm adjustment (seed 20260927, 5,000 permutations) |

### Pipeline

```mermaid
flowchart LR
    D[Raw data<br/>OULAD · XuetangX · HarvardX] --> P[primary<br/>baselines + 65,000 draws]
    P --> S[summaries<br/>bootstrap · local results]
    P --> C[cells<br/>unusualness · tolerance surface · paths]
    P --> X[depth<br/>exposure · influence · local reassessment]
    X --> V[validation<br/>exact leave-one-person-out refits]
    X --> M[mechanism<br/>dose-response · local predictors · random bank · matching]
    S --> F[frontier<br/>persistence frontier · local divergence]
    D --> H[hx-rules<br/>missing-activity Rule A vs B]
    M --> G[figures]
    C --> G
    X --> G
    G --> R[verify<br/>compare with reference/]
```

## Running stages

Run a stage on its own with `make primary`, `make summaries`, `make cells`, `make depth`, `make validation`,
`make mechanism`, `make frontier`, `make hx-rules`, `make figures`. `make verify` compares every generated table with
`reference/` (relative tolerance 1e-9; text, column names, and row order exact). `make test` runs the unit tests.

Environment variables: `LRR_DATA` (default `./data`) and `LRR_RESULTS` (default `./results`).

Stage dependencies are linear: `primary` → `summaries` → `cells` → `depth` → `validation` → `mechanism` →
`frontier` → `hx-rules` → `figures`. To skip the longest stage while inspecting the later ones, copy
`reference/primary/primary_replicates.parquet` and `reference/primary/baseline_point.csv` into `results/primary/`.

### Runtime

Measured on a 12-core Apple-silicon laptop, Python 3.13.4, one process per stage (`hx-rules` uses 8 worker processes), from a fresh clone and fresh virtual environment. The whole pipeline takes about 50 minutes.

| Stage | Command | Wall time |
|---|---|---:|
| 1 | `make primary` | 15 min |
| 2 | `make summaries` | 1.3 min |
| 3 | `make cells` | 1 s |
| 4 | `make depth` | 1.1 min |
| 5 | `make validation` | 20 s |
| 6 | `make mechanism` | 18 min |
| 7 | `make frontier` | 1 min |
| 8 | `make hx-rules` | 13 min |


## Data

Raw learner data are **not** stored here. Put the files below under `data/` (or `LRR_DATA`);
`scripts/fetch_data.py` verifies size and SHA-256 for every file.

| Dataset | Source | How to obtain | Expected path |
|---|---|---|---|
| **OULAD** (Open University Learning Analytics Dataset, CC BY 4.0) | Kuzilek, Hlosta, Zdrahal, *Scientific Data* 4, 170171 (2017), [doi:10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171); archive [doi:10.6084/m9.figshare.5081998.v1](https://doi.org/10.6084/m9.figshare.5081998.v1) | automatic: `python scripts/fetch_data.py` ([direct link](https://ndownloader.figshare.com/files/8606371), 46.7 MB, SHA-256 `90dda450…c825ec`) | `data/oulad/*.csv` |
| **XuetangX** (KDD Cup 2015 training release) | competition page [biendata.xyz/competition/kddcup2015](https://www.biendata.xyz/competition/kddcup2015/) (login); redistribution [moocdata.cn/data/user-activity](http://moocdata.cn/data/user-activity) | download `kddcup15.zip` (157,557,793 bytes, SHA-256 `5e267fdc…cf0d55`) into `data/`, then `python scripts/fetch_data.py` unpacks it | `data/kdd15/{date.csv, enrollment_train.csv, truth_train.csv, train.zip}` |
| **HarvardX** person-course, de-identified v3 | Harvard Dataverse [doi:10.7910/DVN/26147](https://doi.org/10.7910/DVN/26147), file `HXPC13_DI_v3_11-13-2019.tab` (guestbook form required) | manual download, 39,454,481 bytes, SHA-256 `1641ccfd…bf70e5` | `data/harvardx/HXPC13_DI_v3_11-13-2019.tab` |

OULAD is large (the click table alone is 433 MB) and the other two cannot be redistributed, so only checksums and
links are kept in the repository.

## Repository layout

```
src/lrr/
  paths.py              data and result locations
  design.py             constants, seeds, status labels, exact estimators
  oulad_build.py        registration-level OULAD frame from the raw tables
  primary.py            loaders for the three datasets, baselines, 65,000-draw simulation
  primary_summaries.py  status summaries, tolerance surface, bootstrap, per-context results
  cell_summaries.py     cell-level summaries, unusualness, nested-path first crossings
  exposure_influence.py exposure accounting, person influence, local reassessment
  influence_validation.py  exact leave-one-person-out check of the influence expression
  mechanism.py          dose-response, explanatory models, local predictor tests, saturation
  mechanism_bank.py     extra grid, 2,000-draw random bank, exposure matching
  support.py            common-support check of structured versus random deletions
  local_depth.py        local divergence and crossing contrasts
  frontier.py           persistence frontier and scenario heterogeneity
  hx_rules.py           HarvardX missing-activity Rule A versus Rule B
  erasure.py            person-level erasure of the raw OULAD tables
  figures_depth.py      summary figures
  figures_main.py       four main figures
  verify.py             comparison with reference/
scripts/fetch_data.py   download and checksum tool
tests/                  unit tests (labels, seeds, pools, estimators, erasure)
reference/              66 reference tables from the original run (3.3 MB)
```

`reference/` mirrors `results/`: `primary/`, `depth/`, `validation/`, `mechanism/{tables,diagnostics}/`,
`frontier/`, `supplement/hx_rule_b/`. It contains tables only; draw-level intermediates are regenerated by the pipeline,
except `reference/primary/primary_replicates.parquet` (the 65,000-draw record, 2.5 MB), which lets any later stage be
run and checked without repeating stage 1.

## Environment

`numpy 2.1.3`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.8.0`, `pyarrow 23.0.1`, `matplotlib 3.10.8`.
The fitted slopes use the scikit-learn solver; a hand-written Newton solver differs from it by up to 1.5e-4 on
HarvardX, so the pinned versions are part of the specification.

## Citation

If you use this code, please cite:

> *When Learner Records Are Deleted: Finding-Specific Persistence Across Three Learning Analytics Datasets.*
