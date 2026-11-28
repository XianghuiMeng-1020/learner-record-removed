"""Filesystem layout shared by every stage of the pipeline.

Raw data are read from ``LRR_DATA`` (default: ``<repo>/data``) and all generated
files are written below ``LRR_RESULTS`` (default: ``<repo>/results``).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("LRR_DATA", REPO / "data")).resolve()
RESULTS = Path(os.environ.get("LRR_RESULTS", REPO / "results")).resolve()

RAW_OULAD = DATA / "oulad"
RAW_KDD = DATA / "kdd15"
RAW_HX = DATA / "harvardx"
HX_FILE = RAW_HX / "HXPC13_DI_v3_11-13-2019.tab"

PRIMARY = RESULTS / "primary"
DEPTH = RESULTS / "depth"
VALIDATION = RESULTS / "validation"
MECHANISM = RESULTS / "mechanism"
FRONTIER = RESULTS / "frontier"
SUPPLEMENT = RESULTS / "supplement"
FIGURES = RESULTS / "figures"

REFERENCE = REPO / "reference"
REFERENCE_RULE_A = REFERENCE / "historical_rule_a"
