#!/usr/bin/env python3
"""Prove erased id_student values are absent from every learner table.

Uses synthetic tables plus one read-only check on the real OULAD extract.
"""

from __future__ import annotations

import pandas as pd
import pytest

from lrr.erasure import erase_student_ids
from lrr.paths import RAW_OULAD


def _synthetic():
    return {
        "courses": pd.DataFrame({"code_module": ["AAA"], "code_presentation": ["2013J"]}),
        "assessments": pd.DataFrame({"id_assessment": [1], "code_module": ["AAA"]}),
        "vle": pd.DataFrame({"id_site": [10], "code_module": ["AAA"]}),
        "studentInfo": pd.DataFrame({"id_student": [1, 1, 2], "code_module": ["AAA", "BBB", "AAA"]}),
        "studentRegistration": pd.DataFrame({"id_student": [1, 2], "code_presentation": ["2013J", "2013J"]}),
        "studentAssessment": pd.DataFrame({"id_student": [1, 2], "id_assessment": [1, 1]}),
        "studentVle": pd.DataFrame({"id_student": [1, 1, 2], "date": [0, 3, 1]}),
    }


def test_synthetic_removes_all_registrations_for_a_person():
    erased = erase_student_ids(_synthetic(), [1])
    for name in ("studentInfo", "studentRegistration", "studentAssessment", "studentVle"):
        assert 1 not in set(erased[name]["id_student"]), name
        assert set(erased[name]["id_student"]) == {2}
    assert len(erased["courses"]) == 1
    assert len(erased["assessments"]) == 1
    assert len(erased["vle"]) == 1


def test_real_oulad_absence_only():
    raw_dir = RAW_OULAD
    if not (raw_dir / "studentInfo.csv").exists():
        pytest.skip("OULAD raw tables are not available")
    info = pd.read_csv(raw_dir / "studentInfo.csv", usecols=["id_student"])
    target = int(info["id_student"].iloc[0])
    # Same person can have several registrations; all must go.
    tables = {
        "courses": pd.read_csv(raw_dir / "courses.csv"),
        "assessments": pd.read_csv(raw_dir / "assessments.csv"),
        "vle": pd.read_csv(raw_dir / "vle.csv"),
        "studentInfo": pd.read_csv(raw_dir / "studentInfo.csv"),
        "studentRegistration": pd.read_csv(raw_dir / "studentRegistration.csv"),
        "studentAssessment": pd.read_csv(raw_dir / "studentAssessment.csv"),
        "studentVle": pd.read_csv(raw_dir / "studentVle.csv", usecols=["id_student", "code_module", "code_presentation", "date"]),
    }
    before_regs = int((tables["studentInfo"]["id_student"] == target).sum())
    assert before_regs >= 1
    erased = erase_student_ids(tables, [target])
    for name in ("studentInfo", "studentRegistration", "studentAssessment", "studentVle"):
        left = int((erased[name]["id_student"] == target).sum())
        assert left == 0, name
    assert len(erased["courses"]) == len(tables["courses"])
    print(f"erased id_student {target}; registrations removed {before_regs}; absent in all learner tables")

