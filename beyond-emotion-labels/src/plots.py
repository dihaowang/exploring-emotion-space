"""Generate the six figures using only the public aggregate tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, RUST, BLUE = "#172f45", "#00786d", "#b34423", "#43689a"


def table(name):
    return pd.read_csv(ROOT / "results" / f"{name}.tsv", sep="\t")


def axes(title, subtitle):
    fig, ax = plt.subplots(figsize=(8, 4.35))
    fig.subplots_adjust(left=0.26, bottom=0.18, right=0.95, top=0.76)
    fig.text(0.055, 0.90, title, fontsize=15, weight="bold", color=INK)
    fig.text(0.055, 0.82, subtitle, fontsize=10, color="#415469")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#becbd4")
    ax.tick_params(length=0, pad=7, labelcolor=INK)
    ax.set_axisbelow(True)
    return fig, ax


def forest(name, title, subtitle, d, labels, field, units):
    fig, ax = axes(title, subtitle)
    ax.grid(axis="x", color="#e5edf0")
    ax.axvline(0, color="#8797a0", lw=1)
    for i, (_, r) in enumerate(d.iterrows()):
        c = TEAL if i == 0 else BLUE
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2)
        ax.scatter(r[field], i, s=65, color=c, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_xlabel(units, labelpad=9, color=INK)
    return name, fig


def render():
    yield forest(
        "words",
        "Does a repeated word predict a closer match?",
        "87 people   /   Different-word minus same-word distance, with 95% bootstrap intervals",
        table("labels").iloc[[0, 2, 3, 1]],
        ["Body · robust", "Body · standard", "Body · ranks", "Ratings · standard"],
        "gap",
        "Mean squared distance gap per dimension",
    )
    fig, ax = axes(
        "One voltage, several ways to get there",
        "Simulation   /   6,000 trials per curve at noise SD 3",
    )
    fig.subplots_adjust(left=0.12, right=0.76)
    w = table("erp")
    for col, c, ls in zip(
        ["attenuation", "probability", "jitter", "overlap"],
        [INK, RUST, TEAL, BLUE],
        ["-", "--", "-", ":"],
        strict=True,
    ):
        ax.plot(w.time_ms, w[col], ls=ls, color=c, label=col.capitalize(), lw=2)
    ax.axvline(300, ls=":", color="grey", lw=1)
    ax.set(xlabel="Time (ms)", ylabel="Mean voltage (a.u.)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    yield "erp", fig
    yield forest(
        "neural",
        "Does cue history change context similarity?",
        "Intracranial recordings   /   Across different cues, excluding nearby trials · nominal 95% intervals",
        table("rsa").query("measure=='context_across_items'"),
        ["Amygdala", "Hippocampus", "Prefrontal", "Orbitofrontal", "Temporal"],
        "difference",
        "Extinguished minus always-safe cue contrast",
    )
    yield forest(
        "task",
        "What does the recovery curve add?",
        "33 participants   /   Leave-one-person-out prediction · conditional 95% bootstrap intervals",
        table("device").query("skip_s==0 and penalty==10"),
        ["Past errors", "+ Tank levels", "+ Level changes"],
        "gain",
        "Reduction in mean absolute error (tank units)",
    )
    yield forest(
        "time",
        "Which estimates travel across weeks?",
        "187 participants   /   Disjoint item pairs · 95% participant bootstrap intervals",
        table("contrasts").iloc[:3],
        ["Rating SD", "Log half-life", "Rank transform¹"],
        "correlation",
        "Cross-week correlation      ¹ Log half-life after transforming ratings",
    )
    fig, ax = axes(
        "Two observation periods leave a tie",
        "Simulation   /   189 people per cohort · 2,000 cohorts per model and setting",
    )
    fig.subplots_adjust(left=0.13, right=0.75)
    for rate, c in zip([0.9, 0.75, 0.6], [INK, TEAL, RUST], strict=True):
        d = table("waves").query("n==189 and accuracy==@rate")
        ax.plot(d.waves, d.balanced * 100, "o-", color=c, label=f"{rate:.0%}", lw=2)
    ax.set(
        xticks=[2, 3, 4, 6, 8],
        ylim=(45, 103),
        xlabel="Measurement periods",
        ylabel="Model recovery (%)",
    )
    ax.grid(axis="y", color="#e5edf0")
    ax.legend(
        title="Per-period\naccuracy",
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        frameon=False,
    )
    yield "waves", fig


if __name__ == "__main__":
    for name, fig in render():
        fig.savefig(ROOT / "figures" / f"{name}.png", dpi=180)
        plt.close(fig)
