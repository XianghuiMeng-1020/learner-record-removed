#!/usr/bin/env python3
"""Person-level erasure of raw OULAD learner tables.

This function deletes rows. It does not compute findings.
Derived tables must be rebuilt by the caller from the returned tables.
"""

from __future__ import annotations

LEARNER_TABLES = (
    "studentInfo",
    "studentRegistration",
    "studentAssessment",
    "studentVle",
)

ID_COLUMN = {
    "studentInfo": "id_student",
    "studentRegistration": "id_student",
    "studentAssessment": "id_student",
    "studentVle": "id_student",
}


def erase_student_ids(raw_tables: dict, ids_to_remove) -> dict:
    """Return a new dict of tables with every row for ids_to_remove removed.

    courses, assessments, and vle are copied through unchanged because they
    are not learner-attributed. Every learner-linked table listed in
    LEARNER_TABLES is filtered on id_student.
    """
    remove = {int(i) for i in ids_to_remove}
    out = {}
    for name, table in raw_tables.items():
        if name not in ID_COLUMN:
            out[name] = table.copy()
            continue
        column = ID_COLUMN[name]
        if column not in table.columns:
            raise KeyError(f"{name} has no {column}")
        kept = table.loc[~table[column].astype("int64").isin(remove)].copy()
        out[name] = kept
    return out
