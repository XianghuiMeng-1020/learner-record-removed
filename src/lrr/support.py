"""Common-support check: where do structured deletions fall relative to random deletions?

For each dataset, fraction, and structured scenario (low activity, unsuccessful), and for
each exposure dimension, report the share of structured draws below or above the range
spanned by the random draws of the same size, and the share outside that range on at
least one dimension.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lrr.paths import DEPTH, MECHANISM

DIMENSIONS = {
    "row": "row_fraction",
    "activity": "activity_fraction",
    "unsuccessful": "unsuc_fraction",
    "zero_engagement": "zero_fraction",
}


def support_tables(exposure: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    breakdown, summary = [], []
    for (dataset, fraction), cell in exposure.groupby(["dataset", "fraction"]):
        random = cell[cell.scenario == "R1"]
        for scenario in ("R2", "R3"):
            structured = cell[cell.scenario == scenario]
            rec = {"dataset": dataset, "fraction": fraction, "scenario": scenario}
            outside = np.zeros(len(structured), dtype=bool)
            for name, col in DIMENSIONS.items():
                lo, hi = random[col].min(), random[col].max()
                values = structured[col]
                rec[f"{name}_share_deleted_below"] = round(float((values < lo).mean()), 3)
                rec[f"{name}_share_deleted_above"] = round(float((values > hi).mean()), 3)
                rec[f"{name}_share_deleted_struct_med"] = round(float(values.median()), 4)
                rec[f"{name}_share_deleted_rand_min"] = round(float(lo), 4)
                rec[f"{name}_share_deleted_rand_max"] = round(float(hi), 4)
                outside |= ((values < lo) | (values > hi)).to_numpy()
            breakdown.append(rec)
            summary.append({
                "dataset": dataset, "fraction": fraction, "scenario": scenario,
                "n": len(structured), "n_out": int(outside.sum()),
                "share_out": round(float(outside.mean()), 3),
            })
    order = ["row", "activity", "unsuccessful", "zero_engagement"]
    suffix = ["below", "above", "struct_med", "rand_min", "rand_max"]
    cols = ["dataset", "fraction", "scenario"] + [f"{d}_share_deleted_{s}" for d in order for s in suffix]
    return pd.DataFrame(breakdown)[cols], pd.DataFrame(summary)


def main() -> None:
    exposure = pd.read_parquet(DEPTH / "exposure_replicates.parquet")
    breakdown, summary = support_tables(exposure)
    (MECHANISM / "diagnostics").mkdir(parents=True, exist_ok=True)
    (MECHANISM / "tables").mkdir(parents=True, exist_ok=True)
    breakdown.to_csv(MECHANISM / "diagnostics" / "support_dimension_breakdown.csv", index=False)
    summary.to_csv(MECHANISM / "tables" / "SUPPORT_FROM_FROZEN_400.csv", index=False)
    print("WROTE support tables", len(breakdown), len(summary), flush=True)


if __name__ == "__main__":
    main()
