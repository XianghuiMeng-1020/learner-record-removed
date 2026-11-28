<h1 align="center">🗑️ Learner Record Removed</h1>

<p align="center">
  <b>When Learner Records Are Removed: Why Learning Analytics Findings Can Change Differently</b><br>
  Finding-specific persistence under person-level deletion across three public learning-analytics datasets.
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="datasets" src="https://img.shields.io/badge/datasets-OULAD%20%C2%B7%20XuetangX%20%C2%B7%20HarvardX-0072B2">
  <img alt="deletion draws" src="https://img.shields.io/badge/deletion%20draws-65%2C000-E69F00">
  <img alt="harvardx" src="https://img.shields.io/badge/HarvardX-Rule%20B%20primary-2ea44f">
  <img alt="exact refits" src="https://img.shields.io/badge/estimator-exact%20refit%20per%20draw-4D4D4D">
  <img alt="reproducibility" src="https://img.shields.io/badge/reference%20tables-verified-2ea44f">
  <img alt="tests" src="https://img.shields.io/badge/tests-12%20passing-2ea44f">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#research-questions">Research questions</a> ·
  <a href="#results-at-a-glance">Results</a> ·
  <a href="#harvardx-event-count-rule">HarvardX rule</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#data">Data</a>
</p>

---

Saying "we deleted 20 % of learners" does not tell you whether a result still means the same thing afterwards.
This repository removes **people** (all registrations of a person go together) from OULAD, XuetangX and HarvardX,
refits two findings exactly after every deletion, and compares each movement with matched random deletion and with a
tolerance fixed in advance, at pooled and at local (module / course) grain.

HarvardX uses **Rule B** as the default primary preprocessing (see [HarvardX event-count rule](#harvardx-event-count-rule)).

## Quick start

```bash
git clone https://github.com/XianghuiMeng-1020/learner-record-removed.git
cd learner-record-removed
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_data.py   # fetches OULAD, checks all three datasets (see Data)
make all                       # all stages, figures, and a check against reference/
```

`make verify` compares every generated table with `reference/`. Total runtime is about 50 minutes on a 12-core Apple-silicon laptop.

## Research questions

1. **RQ1.** When the same fraction of persons is deleted, how do the deletion pools differ in the rows, activity, and outcome-relevant observations they remove, and how does persistence differ across learning-analytics findings?
2. **RQ2.** How do movement relative to matched random deletion, the size of that movement, and a tolerance declared beforehand together describe structured person-level deletion?
3. **RQ3.** When the pooled activity–outcome slope remains within its declared tolerance, how often do module- or course-level estimates remain within that tolerance across repeated deletions?

Two findings are tracked throughout:

- **A** — share of registrations with zero early / recorded engagement (bound 0.02).
- **B** — unpenalised logistic slope of unsuccessful outcome on \(\log_2(1+\mathrm{activity})\) (bound \(\log 1.10\)).

## Results at a glance

Baselines (full data) and nominal 20 % deletion from the low-activity pool (median of 400 draws). HarvardX numbers are **Rule B**.

| | OULAD | XuetangX | HarvardX (Rule B) |
|---|---:|---:|---:|
| Persons / registrations | 28,785 / 32,593 | 79,186 / 120,542 | 301,609 / 338,223 |
| Local instructional units | 22 | 39 | 5 |
| **A** engagement prevalence | 0.144 | 0.305 | 0.427 |
| **B** activity–outcome slope | −0.255 | −0.286 | −0.882 |
| Low-activity pool (share of persons) | 20.1 % | 26.3 % | 26.7 % |
| Analytic records removed at 20 % low-activity | 18.8 % | 14.9 % | 19.2 % |
| Operationalized activity removed | 0.25 % | 0 % | 0 % |
| Unsuccessful records removed | 30.5 % | 15.8 % | 19.6 % |
| No-engagement records removed | 86.4 % | 48.8 % | 44.2 % |
| Absolute slope influence in low-activity pool | 28.5 % | 29.4 % | 0.28 % |
| Median absolute slope influence removed | 28.3 % | 22.4 % | 0.21 % |
| Median exact signed slope movement | −0.0496 | −0.0703 | +0.0022 |
| Random-relative position of median absolute movement | 100 | 100 | 41 |
| Share of \(\log(1.10)\) bound used | 52.1 % | 73.8 % | 2.3 % |
| Altered under \(\log(1.10)\) | 0 % | 0 % | 0 % |
| Altered under \(\log(1.05)\) | 82.5 % | 100 % | 0 % |
| Structured draws above maximum random movement | 400 / 400 | 400 / 400 | 0 / 400 |

* Finding **A** moves with the deleted zero-engagement rows, not with the nominal person fraction.
* On OULAD and XuetangX the pooled slope stays inside \(\log(1.10)\) while moving far beyond matched random deletion; distance to the bound, not size of movement, sets the label.
* Local labels can diverge from the pooled label: under the same 20 % low-activity deletion the slope crosses the bound in at least 0.8 of draws in 3 of 22 OULAD module-presentations and 3 of 39 XuetangX courses. Under Rule B, HarvardX has 1.5 % altered draws in one course (CB22x/2013_Spring) and zero in the other four; no course is recurrently altered.
* Person-level influence from a one-step Newton expression is checked against exact leave-one-person-out refits (stratified sample of 100 people per dataset; Spearman absolute correlations 0.997 / 0.999 / 0.994).

### Figures

<p align="center">
  <img src="assets/exposure-and-influence.png" width="760" alt="Exposure removed at 20 percent deletion and slope movement against signed slope influence removed">
</p>
<p align="center"><sub>Top: shares of rows, activity, and zero-engagement rows removed at nominal 20 % deletion. Bottom: slope movement tracks the signed slope influence removed; the low-activity draws sit in a region no random draw reaches.</sub></p>

<p align="center">
  <img src="assets/tolerance.png" width="760" alt="Median movement divided by the tolerance against position versus matched random deletion">
</p>
<p align="center"><sub>Median movement divided by its tolerance (horizontal line = 1) against the position of the structured deletion among matched random deletions.</sub></p>

## HarvardX event-count rule

HarvardX leaves `nevents` blank for some person–course rows. The **primary analysis uses Rule B**:

| Rule | Role | Definition | Low-activity pool | Baseline slope | Low-20 % slope movement |
|---|---|---|---:|---:|---:|
| **B** | **primary** | missing `nevents` becomes zero only when `viewed = 0`; observed positive counts are kept; `viewed = 1` with missing `nevents` is excluded from the slope | 80,409 persons (26.7 %) | −0.8821 | +0.0022 |
| **A** | historical / sensitivity | every `viewed = 0` row is set to zero (including 49,769 rows with observed positive counts) | 122,624 persons (40.7 %) | −0.8776 | +0.0016 |

Rule B facts used in the primary HarvardX analysis: 144,367 `viewed = 0` records; 94,598 missing counts recoded to zero; 49,769 positive counts preserved; 64,680 `viewed = 1` / missing-count records excluded from the slope; slope cohort 273,543 records; unsuccessful-person pool 296,872; requested deletion at 20 % is 60,322 people (≈75.0 % of the low-activity pool).

**Implementation note.** An earlier implementation also recoded positive event counts to zero whenever `viewed = 0`. That behaviour is retained only as the historical Rule A diagnostic (`LRR_HX_RULE=A`, and the frozen tables under `reference/historical_rule_a/`). The default pipeline (`LRR_HX_RULE=B`, the unset default) keeps observed counts and matches the published primary analysis. Rerunning the affected HarvardX analyses under Rule B preserved the principal qualitative conclusions (pooled slope preserved under \(\log(1.10)\); no recurrent local alteration).

Default commands never select Rule A. The `make hx-rules` stage regenerates the Rule B grid, local courses, matching diagnostics, and influence validation, and spot-checks Rule A against the frozen historical replicates.

## How it works

### Study design

| Element | Specification |
|---|---|
| Unit of deletion | person (all registrations of one person) |
| Scenarios | **R1** random · **R2** tie-inclusive bottom activity quintile · **R3** at least one unsuccessful record · **R4** 100 nested random paths |
| Primary fractions | 1, 2, 5, 10, 20 % of persons |
| Supplementary resolution grid | 3, 4, 7.5, 15 % (descriptive; not primary) |
| Draws | 400 per cell (seeds from base 20260925; resolution grid and 2,000-draw random bank from base 20260927) |
| Findings | **A** zero-engagement prevalence (bound 0.02) · **B** unpenalised logistic slope (bound \(\log 1.10\)) |
| Labels | unresolved → preserved-null → altered if exactly one estimate is inside the bound → reversed → preserved → altered; bound is inclusive |
| Estimator | refit on every draw (scikit-learn `LogisticRegression`, no penalty, lbfgs, `max_iter=200`); 50-row floor for any refit |
| Uncertainty | 1,000 person-cluster bootstrap resamples of each baseline |
| Mechanism tests | eight permutation tests with Holm adjustment (seed 20260927, 5,000 permutations); HarvardX is descriptive and is not in this family |

### No-engagement sensitivity (Finding A)

At 1 %, 2 %, and 3 % low-activity deletion: zero altered draws in all three datasets under the two-percentage-point criterion. At 4 %: OULAD 74 %; XuetangX and HarvardX 100 %. From 5 % onward: all draws altered. At 5 %, no draws are altered if the bound is raised to three percentage points.

### Common-support matching

Matching uses a 2,000-draw random bank, four observable evidence-loss variables, random-bank standardization, Euclidean distance, fifteen nearest neighbours, and the median signed reference movement. The focal 20 % low-activity deletion has no common raw-data support on all three datasets. For HarvardX Rule B, 1 % unsuccessful-person deletion has 145 / 400 supported draws with exposure-only median absolute residual 0.000387. An influence-added matching diagnostic exists only under historical Rule A and is not compared directly with the Rule B exposure-only residual.

### Pipeline

```mermaid
flowchart LR
    D[Raw data<br/>OULAD · XuetangX · HarvardX Rule B] --> P[primary<br/>baselines + 65,000 draws]
    P --> S[summaries<br/>bootstrap · local results]
    P --> C[cells<br/>unusualness · tolerance surface · paths]
    P --> X[depth<br/>exposure · influence · local reassessment]
    X --> V[validation<br/>exact leave-one-person-out refits]
    X --> M[mechanism<br/>dose-response · local predictors · random bank · matching]
    S --> F[frontier<br/>persistence frontier · local divergence]
    D --> H[hx-rules<br/>Rule B grid + Rule A spot-check]
    M --> G[figures]
    C --> G
    X --> G
    G --> R[verify<br/>compare with reference/]
```

## Running stages

Run a stage on its own with `make primary`, `make summaries`, `make cells`, `make depth`, `make validation`,
`make mechanism`, `make frontier`, `make hx-rules`, `make figures`. `make verify` compares every generated table with
`reference/` (relative tolerance 1e-9; text, column names, and row order exact). `make test` runs the unit tests.

Environment variables: `LRR_DATA` (default `./data`), `LRR_RESULTS` (default `./results`), and `LRR_HX_RULE`
(default `B`; set to `A` only to replay the historical HarvardX implementation against
`reference/historical_rule_a/`).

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
  hx.py                 HarvardX Rule B (default) / Rule A event-count helpers
  paths.py              data and result locations
  design.py             constants, seeds, status labels, exact estimators
  oulad_build.py        registration-level OULAD frame from the raw tables
  primary.py            loaders for the three datasets, baselines, 65,000-draw simulation
  primary_summaries.py  status summaries, tolerance surface, bootstrap, per-context results
  cell_summaries.py     cell-level summaries, unusualness, nested-path first crossings
  exposure_influence.py exposure accounting, person influence, local reassessment
  influence_validation.py  exact leave-one-person-out check of the influence expression
  mechanism.py          dose-response, explanatory models, local predictor tests, saturation
  mechanism_bank.py     resolution grid, 2,000-draw random bank, exposure matching
  support.py            common-support check of structured versus random deletions
  local_depth.py        local divergence and crossing contrasts
  frontier.py           persistence frontier and scenario heterogeneity
  hx_rules.py           Rule B grid / matching / validation; Rule A historical spot-check
  erasure.py            person-level erasure of the raw OULAD tables
  figures_depth.py      summary figures
  figures_main.py       four main figures
  verify.py             comparison with reference/
scripts/fetch_data.py   download and checksum tool
tests/                  unit tests (labels, seeds, pools, estimators, erasure, HarvardX rules)
reference/              primary Rule B reference tables (OULAD / XuetangX unchanged)
reference/historical_rule_a/   frozen historical Rule A HarvardX implementation
reference/supplement/hx_rule_b/  Rule B grid, local courses, matching, validation
```

`reference/` mirrors `results/`: `primary/`, `depth/`, `validation/`, `mechanism/{tables,diagnostics}/`,
`frontier/`, `supplement/hx_rule_b/`. Draw-level intermediates are regenerated by the pipeline, except
`reference/primary/primary_replicates.parquet`, which lets any later stage be run and checked without repeating
stage 1.

## Environment

`numpy 2.1.3`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.8.0`, `pyarrow 23.0.1`, `matplotlib 3.10.8`.
The fitted slopes use the scikit-learn solver; a hand-written Newton solver differs from it by up to 1.5e-4 on
HarvardX, so the pinned versions are part of the specification.

## Citation

If you use this code, please cite:

> *When Learner Records Are Removed: Why Learning Analytics Findings Can Change Differently.*
