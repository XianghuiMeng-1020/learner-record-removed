#!/usr/bin/env python3
"""Four main figures drawn from the generated result tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lrr.paths import DEPTH, FIGURES, MECHANISM  # noqa: E402

OUT = FIGURES / "main"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY = "#0072B2", "#E69F00", "#4D4D4D"
DS_COLOR = {"OULAD": BLUE, "KDD": ORANGE, "HX": GRAY}
DS_NAME = {"OULAD": "Open University", "KDD": "XuetangX", "HX": "HarvardX"}
SCEN_NAME = {"R1": "Random", "R2": "Low activity", "R3": "Unsuccessful"}
SCEN_COLOR = {"R1": BLUE, "R2": ORANGE, "R3": GRAY}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1():
    exp = pd.read_csv(DEPTH / "exposure_summary.csv")
    exp = exp[(exp.fraction == 0.2) & (exp.scenario.isin(["R1", "R2", "R3"]))]
    master = pd.read_parquet(MECHANISM / "derived" / "draw_level_master.parquet")
    m = master[(master.finding == "B") & (master.fraction == 0.2) & (master.scenario.isin(["R1", "R2", "R3"]))]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.4), gridspec_kw={"height_ratios": [1.15, 1]})
    metrics = [
        ("median_row_fraction", "Rows"),
        ("median_activity_fraction", "Activity"),
        ("median_zero_fraction", "Zero-engagement rows"),
    ]
    x = np.arange(3)
    width = 0.24
    for ax, ds in zip(axes[0], ["OULAD", "KDD", "HX"]):
        sub = exp[exp.dataset == ds]
        for i, sc in enumerate(["R1", "R2", "R3"]):
            row = sub[sub.scenario == sc].iloc[0]
            vals = [row[k] for k, _ in metrics]
            ax.bar(x + (i - 1) * width, vals, width, color=SCEN_COLOR[sc], label=SCEN_NAME[sc] if ds == "OULAD" else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["Rows", "Activity", "Zero\nrows"], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(DS_NAME[ds])
        if ds == "OULAD":
            ax.set_ylabel("Share removed at 20%")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    for ax, ds in zip(axes[1], ["OULAD", "KDD", "HX"]):
        sub = m[m.dataset == ds]
        for sc in ["R1", "R2", "R3"]:
            s = sub[sub.scenario == sc]
            ax.scatter(s["sum_signed_influence"], s["signed_movement"], s=8, alpha=0.45,
                       color=SCEN_COLOR[sc], linewidths=0, label=SCEN_NAME[sc] if ds == "OULAD" else None)
        ax.axhline(0, color="0.6", lw=0.4)
        ax.axvline(0, color="0.6", lw=0.4)
        ax.set_xlabel("Signed slope influence removed")
        if ds == "OULAD":
            ax.set_ylabel("Slope movement")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_evidence.pdf")
    plt.close()


def fig2():
    u = pd.read_csv(DEPTH / "unusualness_materiality.csv")
    u = u[u.scenario.isin(["R1", "R2", "R3"]) & u.finding.isin(["A", "B"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), sharey=False)
    markers = {"R1": "o", "R2": "s", "R3": "D"}
    for ax, finding, title in zip(axes, ["A", "B"], ["Engagement prevalence", "Activity–outcome slope"]):
        sub = u[u.finding == finding]
        for ds in ["OULAD", "KDD", "HX"]:
            for sc in ["R1", "R2", "R3"]:
                s = sub[(sub.dataset == ds) & (sub.scenario == sc)]
                ax.scatter(s["empirical_percentile"], s["movement_over_bound"],
                           c=DS_COLOR[ds], marker=markers[sc], s=28, linewidths=0.3,
                           edgecolors="white", zorder=3)
        ax.axhline(1, color="0.45", lw=0.6)
        ax.set_xlabel("Position versus matched random deletion")
        ax.set_title(title)
        ax.set_xlim(0, 105)
    axes[0].set_ylabel("Median |movement| / tolerance")
    # legend proxies
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=DS_COLOR[d], markersize=6, label=DS_NAME[d])
               for d in ["OULAD", "KDD", "HX"]]
    handles += [Line2D([0], [0], marker=markers[s], color="none", markerfacecolor="0.3", markersize=6, label=SCEN_NAME[s])
                for s in ["R1", "R2", "R3"]]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig2_tolerance.pdf")
    plt.close()


def fig3():
    pri = pd.read_csv(MECHANISM / "tables" / "DOSE_RESPONSE_PRIMARY.csv")
    post = pd.read_csv(MECHANISM / "tables" / "DOSE_RESPONSE_POSTHOC.csv")
    pri["posthoc"] = False
    post["posthoc"] = True
    d = pd.concat([pri, post], ignore_index=True)
    d = d[d.scenario.isin(["R1", "R2", "R3"]) & d.finding.isin(["A", "B"])]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.6), sharex=True, sharey=True)
    styles = {"R1": ("-", BLUE), "R2": ("-", ORANGE), "R3": ("-", GRAY)}
    for col, ds in enumerate(["OULAD", "KDD", "HX"]):
        for row, finding in enumerate(["A", "B"]):
            ax = axes[row, col]
            sub = d[(d.dataset == ds) & (d.finding == finding)].sort_values("fraction")
            for sc, (ls, color) in styles.items():
                s = sub[sub.scenario == sc]
                ax.plot(s.fraction * 100, s.altered_frequency, color=color, lw=1.0, zorder=1)
                orig = s[~s.posthoc]
                extra = s[s.posthoc]
                ax.scatter(orig.fraction * 100, orig.altered_frequency, s=18, color=color, zorder=2)
                ax.scatter(extra.fraction * 100, extra.altered_frequency, s=22, facecolors="white",
                           edgecolors=color, linewidths=0.8, zorder=3)
            ax.set_ylim(-0.05, 1.08)
            ax.set_xlim(0, 22)
            if row == 0:
                ax.set_title(DS_NAME[ds])
            if col == 0 and row == 0:
                ax.set_ylabel("Engagement\nalteration frequency")
            if col == 0 and row == 1:
                ax.set_ylabel("Pooled-slope\nalteration frequency")
            if row == 1:
                ax.set_xlabel("Person fraction (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=SCEN_COLOR[s], marker="o", lw=1, label=SCEN_NAME[s]) for s in ["R1", "R2", "R3"]]
    handles.append(Line2D([0], [0], marker="o", color="0.3", markerfacecolor="white", lw=0, label="Resolution grid"))
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig3_dose.pdf")
    plt.close()


def fig4():
    loc = pd.read_csv(MECHANISM / "tables" / "LOCAL_UNIT_DIAGNOSTICS.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True)
    for ax, ds in zip(axes, ["OULAD", "KDD"]):
        s = loc[loc.dataset == ds]
        ax.scatter(s.low_activity_influence_share, s.alteration_frequency, s=28,
                   color=DS_COLOR[ds], linewidths=0, alpha=0.9)
        ax.set_title(DS_NAME[ds])
        ax.set_xlabel("Share of local slope influence\nin the low-activity pool")
        ax.set_xlim(-0.02, max(0.55, s.low_activity_influence_share.max() + 0.03))
        ax.set_ylim(-0.05, 1.08)
    axes[0].set_ylabel("Local alteration frequency")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_local.pdf")
    plt.close()


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("wrote", list(OUT.glob("fig*.pdf")))
