#!/usr/bin/env python3
"""Summary figures drawn from the depth results."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lrr.paths import DEPTH as SRC, FIGURES  # noqa: E402

FIG = FIGURES / "depth"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
BLUE, ORANGE, GRAY = "#0072B2", "#E69F00", "#4D4D4D"
NAMES = {"OULAD": "Open University", "KDD": "XuetangX", "HX": "HarvardX"}
SCEN = {"R1": "Random", "R2": "Low activity", "R3": "Unsuccessful"}
COLORS = {"R1": BLUE, "R2": ORANGE, "R3": GRAY}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def exposure():
    s = pd.read_csv(SRC / "exposure_summary.csv")
    s = s[np.isclose(s.fraction, 0.20) & s.scenario.isin(["R1", "R2", "R3"])]
    metrics = [
        ("median_nominal_fraction", "Persons"),
        ("median_row_fraction", "Rows"),
        ("median_activity_fraction", "Activity"),
        ("median_zero_fraction", "Zeros"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2), sharey=True)
    x = np.arange(len(metrics))
    width = 0.24
    for ax, ds in zip(axes, ["OULAD", "KDD", "HX"]):
        for i, scen in enumerate(["R1", "R2", "R3"]):
            hit = s[(s.dataset == ds) & (s.scenario == scen)].iloc[0]
            vals = [float(hit[m]) for m, _ in metrics]
            ax.bar(x + (i - 1) * width, vals, width=width, color=COLORS[scen],
                   label=SCEN[scen], edgecolor="white", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in metrics], fontsize=8)
        ax.tick_params(axis="x", pad=2)
        ax.set_title(NAMES[ds])
        ax.set_ylim(0, 1.05)
        ax.axhline(0.20, color="#bbbbbb", lw=0.6, ls=":")
    axes[0].set_ylabel("Median share removed")
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.subplots_adjust(wspace=0.18)
    save(fig, "fig2_exposure")


def unusual():
    u = pd.read_csv(SRC / "unusualness_materiality.csv")
    u = u[u.finding.isin(["A", "B"]) & u.scenario.isin(["R2", "R3"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharex=True)
    markers = {"R2": "o", "R3": "s"}
    colors = {"OULAD": BLUE, "KDD": ORANGE, "HX": GRAY}
    for ax, finding, title, ymax in (
        (axes[0], "A", "Engagement prevalence", 8),
        (axes[1], "B", "Activity–outcome slope", 1.15),
    ):
        sub = u[u.finding == finding]
        for rec in sub.itertuples(index=False):
            ax.scatter(
                rec.empirical_percentile, rec.movement_over_bound,
                c=colors[rec.dataset], marker=markers[rec.scenario],
                s=18 + 90 * rec.fraction, alpha=0.9,
                linewidths=0.3, edgecolors="white", zorder=3,
            )
        ax.axvline(95, color="#888888", lw=0.7, ls="--")
        ax.axhline(1, color="#888888", lw=0.7, ls="--")
        ax.set_title(title)
        ax.set_xlim(-2, 108)
        ax.set_ylim(-0.05, ymax)
        ax.set_xlabel("Percentile among matched random deletions")
    axes[0].set_ylabel("Median absolute movement\n/ primary bound")
    handles = []
    for ds, c in colors.items():
        handles.append(plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markersize=6, label=NAMES[ds]))
    handles.append(plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="black", markersize=6, label="Low activity"))
    handles.append(plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="black", markersize=6, label="Unsuccessful"))
    fig.legend(handles=handles, frameon=False, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig3_unusualness")


def local():
    s = pd.read_csv(SRC / "local_unit_summary.csv")
    b = s[s.finding == "B"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.2), sharex=True)
    for ax, ds in zip(axes, ["OULAD", "KDD", "HX"]):
        sub = b[b.dataset == ds].sort_values("alteration_frequency", ascending=True)
        y = np.arange(len(sub))
        colors = ["#0072B2" if f >= 0.8 else ("#E69F00" if f >= 0.2 else "#9E9E9E") for f in sub.alteration_frequency]
        ax.barh(y, sub.alteration_frequency, color=colors, height=0.8)
        ax.axvline(0.8, color="#333333", lw=0.6, ls="--")
        ax.set_yticks([])
        ax.set_xlim(0, 1.02)
        ax.set_title(f"{NAMES[ds]} ({len(sub)})")
        ax.set_xlabel("Alteration frequency")
        if ds == "HX":
            ax.text(0.55, 2.2, "maximum 0.0025", fontsize=8, color="#333333")
    axes[0].set_ylabel("Module or course, sorted")
    save(fig, "fig4_local")


if __name__ == "__main__":
    exposure()
    unusual()
    local()
    print("ok", FIG)
