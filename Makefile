PY ?= python
export PYTHONPATH := src

.PHONY: all data check-data primary summaries cells depth validation mechanism frontier hx-rules figures reported verify test clean-results

all: primary summaries cells depth validation mechanism frontier hx-rules figures reported verify

data:
	$(PY) scripts/fetch_data.py

check-data:
	$(PY) scripts/fetch_data.py --check

# 1. Baselines and the 65,000-draw deletion simulation (R1-R4, five fractions, three datasets)
primary:
	$(PY) -m lrr.primary

# 2. Status summaries, 1,000-draw person-cluster bootstrap, per-context results
summaries:
	$(PY) -m lrr.primary_summaries

# 3. Cell-level summaries, unusualness, tolerance surface, nested-path crossings
cells:
	$(PY) -m lrr.cell_summaries

# 4. Exposure accounting, person influence, local reassessment, exact-refit influence check
depth:
	$(PY) -m lrr.exposure_influence

validation:
	$(PY) -m lrr.influence_validation

# 5. Mechanism analyses: dose-response, local predictors (Holm family), 2,000-draw random bank, matching, common support
mechanism:
	$(PY) -m lrr.mechanism
	$(PY) -m lrr.mechanism_bank
	$(PY) -m lrr.support

# 6. Persistence frontier and local divergence
frontier:
	$(PY) -m lrr.local_depth
	$(PY) -m lrr.frontier

# 7. HarvardX Rule B grid (Rule A spot-checked against historical_rule_a)
hx-rules:
	$(PY) -m lrr.hx_rules

figures:
	$(PY) -m lrr.figures_depth
	$(PY) -m lrr.figures_main

reported:
	$(PY) scripts/regenerate_reported_tables.py

# Compare every generated table with the shipped reference tables
verify:
	$(PY) -m lrr.verify

test:
	$(PY) -m pytest -q

clean-results:
	rm -rf results
