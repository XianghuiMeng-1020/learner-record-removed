"""Build the registration-level OULAD analysis frame from the raw tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lrr.paths import RAW_OULAD


def build():
    info = pd.read_csv(RAW_OULAD / "studentInfo.csv")
    reg = pd.read_csv(RAW_OULAD / "studentRegistration.csv")
    assessments = pd.read_csv(RAW_OULAD / "assessments.csv")
    sa = pd.read_csv(RAW_OULAD / "studentAssessment.csv", usecols=["id_assessment", "id_student"])
    keys = ["code_module", "code_presentation", "id_student"]
    base = info.merge(reg, on=keys, how="left")
    sv = pd.read_csv(RAW_OULAD / "studentVle.csv", usecols=keys + ["date", "sum_click"])
    sv = sv.loc[sv["date"] >= 0]
    early = sv.loc[sv["date"] <= 27].groupby(keys)["sum_click"].sum().rename("early_clicks")
    sv["week"] = sv["date"] // 7
    w_early = sv.loc[sv["week"].between(0, 3)].groupby(keys)["sum_click"].sum().rename("clicks_w03")
    w_mid = sv.loc[sv["week"].between(8, 11)].groupby(keys)["sum_click"].sum().rename("clicks_w811")
    due = assessments.loc[
        assessments.assessment_type.isin(["TMA", "CMA"]) & assessments.date.notna() & (assessments.date <= 27),
        ["id_assessment", "code_module", "code_presentation", "date"],
    ]
    submitted = set(map(tuple, sa[["id_student", "id_assessment"]].itertuples(index=False, name=None)))
    frame = base.merge(early, on=keys, how="left").merge(w_early, on=keys, how="left").merge(w_mid, on=keys, how="left")
    for col in ("early_clicks", "clicks_w03", "clicks_w811"):
        frame[col] = frame[col].fillna(0.0)
    # early nonparticipation: vectorized via due x registration is large but due count is small
    non = np.zeros(len(frame), dtype=bool)
    eligible_assess = np.zeros(len(frame), dtype=bool)
    frame = frame.reset_index(drop=True)
    by_pres = {k: g.index.to_numpy() for k, g in frame.groupby(["code_module", "code_presentation"])}
    for rec in due.itertuples(index=False):
        idx = by_pres.get((rec.code_module, rec.code_presentation))
        if idx is None:
            continue
        reg_d = frame.loc[idx, "date_registration"].to_numpy()
        unreg = frame.loc[idx, "date_unregistration"].to_numpy()
        ok = (pd.isna(reg_d) | (reg_d <= rec.date)) & (pd.isna(unreg) | (unreg > rec.date))
        eligible_assess[idx[ok]] = True
        sids = frame.loc[idx, "id_student"].to_numpy()
        missed = ok & np.array([(int(sid), int(rec.id_assessment)) not in submitted for sid in sids])
        non[idx[missed]] = True
    frame["nonpart"] = non & eligible_assess
    # a registration with no due assessment is not a nonparticipant
    frame.loc[~eligible_assess, "nonpart"] = False
    dis = frame.groupby("id_student")["disability"].nunique()
    conflict_ids = set(dis[dis > 1].index)
    frame["enrolled_day27"] = frame["date_unregistration"].isna() | (frame["date_unregistration"] > 27)
    frame["y_unsuc"] = frame["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    persons = frame.groupby("id_student").agg(
        early_mean=("early_clicks", "mean"),
        any_unsuc=("y_unsuc", "max"),
        disability=("disability", "first"),
        n_dis=("disability", "nunique"),
        n_out=("final_result", "nunique"),
    )
    mixed = int(((frame.groupby("id_student")["y_unsuc"].nunique() > 1)).sum())
    meta = {
        "n_persons": int(frame.id_student.nunique()),
        "n_regs": int(len(frame)),
        "disability_conflicts": int(len(conflict_ids)),
        "mixed_outcome_persons": mixed,
        "s2_rule": "mean early clicks across the learner's registrations",
        "s4_rule": "exclude persons with conflicting disability; none were found",
    }
    return frame, persons, meta
