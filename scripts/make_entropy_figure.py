"""Figure for SUPPLEMENTAL EXPERIMENT 1: entropy dose-response (fig6).

    source env.sh
    python scripts/make_entropy_figure.py                  # slides
    python scripts/make_entropy_figure.py --style paper    # write-up

Reads results/entropy_sweep/runs/ ONLY. Every panel comes from the training log,
so this figure answers one question with one experiment's data -- it does not
borrow a number from the diversity check. (An earlier version did, which made it
unclear which experiment any given panel belonged to.)
"""

from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import plotstyle

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "entropy_sweep" / "runs"
FIGS = ROOT / "results" / "figures"

BETAS = [0.0, 0.01, 0.05, 0.1, 0.3]
PUBLISHED = [0.0, 0.01, 0.05]  # the range the main grid swept
BASELINES = ["none", "moving_avg", "value"]
SEEDS = (0, 1, 2)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    plotstyle.add_style_args(parser)
    return parser.parse_args()


def parse_stem(stem: str) -> tuple[str, float, int]:
    parts = stem.split("_")
    return "_".join(parts[:-2]), float(parts[-2][1:]), int(parts[-1][1:])


def load_final() -> dict:
    """Last logged row of every run, keyed by (baseline, beta, seed)."""
    out = {}
    for path in sorted(RUNS.glob("*.csv")):
        if path.stem.endswith("_peptides"):
            continue
        out[parse_stem(path.stem)] = list(csv.DictReader(path.open()))[-1]
    return out


def band(ax, xs, series, colour, label) -> None:
    """Mean line with a min-max band: the full observed spread over 3 seeds, which
    is a description of what we saw, not an error bar (decision 7)."""
    arr = np.array(series)
    ax.fill_between(xs, arr.min(axis=0), arr.max(axis=0), color=colour, alpha=0.16,
                    linewidth=0)
    ax.plot(xs, arr.mean(axis=0), color=colour, marker="o", label=label, zorder=3)


def main() -> int:
    import matplotlib.pyplot as plt

    args = parse_args()
    plotstyle.apply_style(args.style, args.paper_width)
    final = load_final()
    missing = [k for k in ((b, e, s) for b in BASELINES for e in BETAS for s in SEEDS)
               if k not in final]
    if missing:
        print(f"missing {len(missing)} cells, e.g. {missing[:3]}; "
              "run scripts/submit_entropy_sweep.sbatch")
        return 1

    panels = [
        (lambda b, e, s: float(final[(b, e, s)]["entropy"]),
         "$H$ (nats)",
         "A.  $\\beta$ does what it is supposed to", "(a)"),
        (lambda b, e, s: float(final[(b, e, s)]["batch_successes_per_1k_calls"]),
         "successes / 1000 calls",
         "B.  ... and past $\\beta = 0.05$ it costs performance", "(b)"),
        (lambda b, e, s: float(final[(b, e, s)]["success_rate"]),
         "final success rate",
         "C.  ... and reliability degrades too", "(c)"),
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=plotstyle.size((14.5, 4.6), (5.5, 2.4))
    )
    xs = np.arange(len(BETAS))
    for ax, (getter, ylabel, title, paper_title) in zip(axes, panels):
        for bl in BASELINES:
            band(ax, xs,
                 [[getter(bl, beta, seed) for beta in BETAS] for seed in SEEDS],
                 plotstyle.BASELINE_COLOURS[bl], plotstyle.BASELINE_LABELS[bl])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{b:g}" for b in BETAS])
        ax.set_xlabel("entropy coefficient  $\\beta$")
        ax.set_ylabel(ylabel)
        plotstyle.panel_title(ax, title, paper=paper_title, loc="left", fontsize=12)
        ax.axvspan(-0.35, len(PUBLISHED) - 0.65, color="#257de0", alpha=0.055,
                   zorder=0, lw=0)
        ax.set_xlim(-0.35, len(BETAS) - 0.65)

    axes[0].axhline(5.141, color=plotstyle.TEXT_SECONDARY, ls=":", lw=1.4, zorder=1)
    axes[0].annotate("max: $\\log 9 + \\log 19$", xy=(-0.3, 5.141), xytext=plotstyle.off(0, 4),
                     textcoords="offset points", fontsize=plotstyle.fs(8.5),
                     color=plotstyle.TEXT_SECONDARY)
    axes[0].set_ylim(0, 5.7)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.86))
    axes[2].set_ylim(0, 1.06)

    plotstyle.note(
        fig, 0.012, -0.015,
        "Shaded band = the full min-max spread over 3 seeds, not a confidence "
        "interval. The tinted region is the range the published grid swept; "
        "$\\beta$ = 0.1 and 0.3 are new.\n"
        "The published range happened to bracket the optimum: $\\beta = 0.05$ is "
        "the best cell for successes/1000 calls under BOTH baselines -- with no "
        "baseline, $\\beta = 0$ is best. Beyond\n$\\beta = 0.05$ the entropy "
        "term starts to dominate the return term.\n"
        "All three panels come from the training logs of one experiment "
        "(results/entropy_sweep/). Diversity is a separate experiment -- see fig8.",
    )
    plotstyle.figure_title(
        fig,
        "Supplemental experiment 1: entropy bonus dose-response, $\\beta$ "
        "extended outward from the published range",
        x=0.012, fontsize=14,
    )
    fig.tight_layout(rect=plotstyle.rect((0, 0, 1, 0.93)))
    out_dir = FIGS / "paper" if plotstyle.is_paper() else FIGS
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("fig6_entropy_dose_response" + plotstyle.ext())
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    plotstyle.bind_caption(out.name)
    if plotstyle.is_paper():
        plotstyle.write_captions(out_dir / "captions_fig6.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
