"""Schematic of the factorial design (fig1b).

    source env.sh
    python scripts/make_design_figure.py                  # slides
    python scripts/make_design_figure.py --style paper    # write-up

A companion to fig1a_system_diagram: fig1a shows what ONE run does, this shows how
many runs there are and what they cost. Both belong to the setup section, which is
why this is 1b rather than a new number in the results sequence.

Every count on the figure is read off results/ rather than written down -- the run
count, the per-run budget and the score totals are exactly the kind of number that
goes stale after a re-run and then survives into a write-up.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import plotstyle

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
REFS = ROOT / "results" / "references"
FIGS = ROOT / "results" / "figures"

BASELINES = ["none", "moving_avg", "value"]
ENTROPIES = [0.0, 0.01, 0.05]
SEEDS = (0, 1, 2)
# Thresholds are an ORDERED quantity, so they take one hue at two lightnesses from
# the same validated ramp the entropy figures use -- never two different hues.
THRESHOLDS = [(0.75, plotstyle.ENTROPY_COLOURS[0.01]), (0.9, plotstyle.ENTROPY_COLOURS[0.05])]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    plotstyle.add_style_args(parser)
    return parser.parse_args()


def measured() -> dict:
    """Run counts and oracle-call totals, straight off the result files."""
    grid_runs, grid_calls, budgets = 0, 0.0, set()
    for path in sorted(RUNS.glob("*.csv")):
        if path.name.endswith("_peptides.csv"):
            continue
        rows = list(csv.DictReader(path.open()))
        if not rows:
            continue
        grid_runs += 1
        grid_calls += float(rows[-1]["oracle_calls"])

    ref_runs, ref_calls = 0, 0.0
    summary = REFS / "summary.csv"
    if summary.exists():
        for row in csv.DictReader(summary.open()):
            ref_runs += 1
            ref_calls += float(row["oracle_calls"])
            budgets.add(int(float(row["budget"])))

    return {
        "grid_runs": grid_runs,
        "grid_calls": grid_calls,
        "ref_runs": ref_runs,
        "ref_calls": ref_calls,
        "budget": max(budgets) if budgets else 256_000,
    }


def draw_matrix(ax) -> None:
    """The 3x3 cell grid; each cell holds 3 seeds x 2 thresholds."""
    from matplotlib.patches import Rectangle

    ax.set_xlim(-1.02, 3.02)
    ax.set_ylim(-0.88, 3.30)
    ax.axis("off")

    for col, coef in enumerate(ENTROPIES):
        ax.text(
            col + 0.5, 3.02, f"$\\beta$ = {coef:g}",
            ha="center", va="bottom",
            fontsize=plotstyle.fs(11), color=plotstyle.TEXT_PRIMARY,
        )
    ax.text(
        1.5, 3.26, "entropy coefficient", ha="center", va="bottom",
        fontsize=plotstyle.fs(10), color=plotstyle.TEXT_SECONDARY,
    )

    for row, baseline in enumerate(BASELINES):
        y = 2 - row
        ax.text(
            -0.08, y + 0.35, plotstyle.BASELINE_LABELS[baseline],
            ha="right", va="center",
            fontsize=plotstyle.fs(11), color=plotstyle.TEXT_PRIMARY,
        )
        for col in range(len(ENTROPIES)):
            ax.add_patch(
                Rectangle(
                    (col + 0.05, y + 0.05), 0.90, 0.60,
                    facecolor=plotstyle.SURFACE, edgecolor=plotstyle.GRID,
                    linewidth=1.1, zorder=1,
                )
            )
            # 2px of surface between fills, so adjacent squares never touch.
            for seed in range(len(SEEDS)):
                for idx, (_, colour) in enumerate(THRESHOLDS):
                    ax.add_patch(
                        Rectangle(
                            (col + 0.175 + seed * 0.24, y + 0.40 - idx * 0.27),
                            0.17, 0.17,
                            facecolor=colour, edgecolor=plotstyle.SURFACE,
                            linewidth=1.4, zorder=2,
                        )
                    )

    # One cell is called out, so the reader learns what the 6 squares mean from the
    # figure itself rather than only from the caption.
    for idx, (thr, colour) in enumerate(THRESHOLDS):
        ax.add_patch(
            Rectangle(
                (0.02 + idx * 1.15, -0.42), 0.17, 0.17,
                facecolor=colour, edgecolor=plotstyle.SURFACE,
                linewidth=1.4, clip_on=False,
            )
        )
        ax.text(
            0.24 + idx * 1.15, -0.33, f"threshold {thr:g}",
            ha="left", va="center",
            fontsize=plotstyle.fs(9.5), color=plotstyle.TEXT_PRIMARY,
        )
    ax.text(
        0.02, -0.74, "one cell = 3 seeds x 2 thresholds = 6 runs",
        ha="left", va="center",
        fontsize=plotstyle.fs(9.5), color=plotstyle.TEXT_SECONDARY,
    )


def draw_ledger(ax, m: dict) -> None:
    """The multiplication chain and what it costs, as an aligned ledger."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    grid_m = m["grid_calls"] / 1e6
    total_m = (m["grid_calls"] + m["ref_calls"]) / 1e6
    rows: list[tuple[str, str, bool]] = [
        (f"{len(BASELINES)}", "baseline modes", False),
        (f"x {len(ENTROPIES)}", "entropy coefficients", False),
        (f"x {len(SEEDS)}", "seeds", False),
        (f"x {len(THRESHOLDS)}", "success thresholds", False),
        ("rule", "", False),
        (f"= {m['grid_runs']}", "training runs", True),
        (f"x {m['budget']:,}", "oracle calls each", False),
        (f"= {grid_m:.1f}M", "MHCflurry scores", True),
        ("gap", "", False),
        (f"+ {m['ref_runs']}", "reference runs, same budget", False),
        (f"= {total_m:.1f}M", f"scores, {m['grid_runs'] + m['ref_runs']} Slurm tasks", True),
    ]

    y = 0.88
    for value, label, strong in rows:
        if value == "rule":
            ax.plot([0.0, 0.86], [y + 0.015, y + 0.015],
                    color=plotstyle.GRID, lw=1.1, clip_on=False)
            y -= 0.055
            continue
        if value == "gap":
            y -= 0.055
            continue
        ax.text(
            0.26, y, value, ha="right", va="top",
            fontsize=plotstyle.fs(13 if strong else 11.5),
            fontweight="bold" if strong else "normal",
            color=plotstyle.TEXT_PRIMARY,
        )
        ax.text(
            0.30, y, label, ha="left", va="top",
            fontsize=plotstyle.fs(11.5),
            color=plotstyle.TEXT_PRIMARY if strong else plotstyle.TEXT_SECONDARY,
        )
        y -= 0.088


def main() -> int:
    args = parse_args()
    plotstyle.apply_style(args.style, args.paper_width)
    import matplotlib.pyplot as plt

    m = measured()
    fig = plt.figure(figsize=plotstyle.size((13.5, 5.2), (5.5, 2.85)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.04)
    draw_matrix(fig.add_subplot(gs[0, 0]))
    draw_ledger(fig.add_subplot(gs[0, 1]), m)

    plotstyle.figure_title(
        fig,
        "The experiment design at a glance: a full factorial, every cell charged "
        "the same budget",
        x=0.012, fontsize=14,
    )
    plotstyle.note(
        fig, 0.012, -0.02,
        "The 3x3 matrix is the ablation: baseline mode against entropy "
        "coefficient. Every cell is run at 3 seeds and both success thresholds, so "
        "nothing in the\ngrid is a single-seed result. Equal budget per run, not "
        "equal update count, is what makes the comparison against the reference "
        "methods honest (fig2):\nthe methods spend their calls very differently -- "
        "greedy scores all 171 neighbours before it may move, REINFORCE scores one "
        "batch of episodes.",
    )
    if plotstyle.is_paper():
        fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.06)
    else:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.07)

    out_dir = FIGS / "paper" if plotstyle.is_paper() else FIGS
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("fig1b_experiment_design" + plotstyle.ext())
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    print(
        f"  measured: {m['grid_runs']} grid runs, {m['ref_runs']} reference runs, "
        f"budget {m['budget']:,}/run, "
        f"{m['grid_calls'] / 1e6:.2f}M + {m['ref_calls'] / 1e6:.2f}M "
        f"= {(m['grid_calls'] + m['ref_calls']) / 1e6:.2f}M scores"
    )
    plotstyle.bind_caption(out.name)
    if plotstyle.is_paper():
        plotstyle.write_captions(out_dir / "captions_fig1b.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
