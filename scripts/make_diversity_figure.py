"""Figure for SUPPLEMENTAL EXPERIMENT 2: same-start-state diversity (fig8).

    source env.sh
    python scripts/make_diversity_figure.py                  # slides
    python scripts/make_diversity_figure.py --style paper    # write-up

Reads results/diversity_check/ ONLY, plus the beta labels from the experiment-1
config. The contrast it draws -- within-start versus pooled -- is the whole point
of the experiment, so both bars come from the same CSVs and neither is borrowed
from the training log.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import plotstyle

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "diversity_check"
FIGS = ROOT / "results" / "figures"

BETAS = [0.0, 0.01, 0.05, 0.1, 0.3]
BASELINES = ["none", "moving_avg", "value"]
SEEDS = (0, 1, 2)

# Mean pairwise Hamming of independent uniform 9-mers: 9 * (1 - 1/20) = 8.55.
RANDOM_HAMMING = 8.55


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    plotstyle.add_style_args(parser)
    return parser.parse_args()


def load() -> dict:
    out = {}
    for path in sorted(RESULTS.glob("*_fixedstart.csv")):
        parts = path.stem.replace("_fixedstart", "").split("_")
        key = ("_".join(parts[:-2]), float(parts[-2][1:]), int(parts[-1][1:]))
        out[key] = list(csv.DictReader(path.open()))
    return out


def summarise(rows: list[dict]) -> tuple[float, float]:
    """(mean within-start Hamming, pooled Hamming) for one cell."""
    per = [r for r in rows if int(r["start_index"]) >= 0]
    pooled = next(r for r in rows if int(r["start_index"]) == -1)
    within = float(np.mean([float(r["mean_pairwise_hamming"]) for r in per]))
    return within, float(pooled["mean_pairwise_hamming"])


def main() -> int:
    import matplotlib.pyplot as plt

    args = parse_args()
    plotstyle.apply_style(args.style, args.paper_width)
    data = load()
    if not data:
        print(f"no results in {RESULTS}; run scripts/run_diversity_check.py")
        return 1

    paper = plotstyle.is_paper()
    fig, axes = plt.subplots(
        1, 3, figsize=plotstyle.size((14.5, 4.9), (5.5, 2.6)), sharey=True
    )
    xs = np.arange(len(BETAS))
    width = 0.36

    # Legend entries are prose on a slide, where the figure has to explain itself
    # unaided. In a 5.5 in column those two strings are wider than the whole
    # figure, so savefig(bbox="tight") grows the canvas around the legend and the
    # panels end up squeezed into a third of their slot. The caption does the
    # explaining in paper mode, so the keys shorten to what they identify.
    within_label = "same start state" if paper else \
        "same start state (the policy's own spread)"
    pooled_label = "pooled over 8 starts" if paper else \
        "pooled over 8 starts (what the training log measures)"

    for ax, bl in zip(axes, BASELINES):
        within_m, pooled_m = [], []
        within_err, pooled_err = [[], []], [[], []]
        for beta in BETAS:
            pairs = [summarise(data[(bl, beta, s)]) for s in SEEDS
                     if (bl, beta, s) in data]
            for idx, means, errs in ((0, within_m, within_err),
                                     (1, pooled_m, pooled_err)):
                vals = [p[idx] for p in pairs] or [0.0]
                m = float(np.mean(vals))
                means.append(m)
                errs[0].append(m - min(vals))
                errs[1].append(max(vals) - m)

        ax.bar(xs - width / 2, within_m, width, yerr=np.array(within_err),
               color=plotstyle.SERIES[0],
               label=within_label,
               error_kw=dict(lw=1.1, ecolor=plotstyle.TEXT_SECONDARY, capsize=2.5))
        ax.bar(xs + width / 2, pooled_m, width, yerr=np.array(pooled_err),
               color=plotstyle.SERIES[1],
               label=pooled_label,
               error_kw=dict(lw=1.1, ecolor=plotstyle.TEXT_SECONDARY, capsize=2.5))
        ax.axhline(RANDOM_HAMMING, color=plotstyle.TEXT_SECONDARY, ls=":", lw=1.4)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{b:g}" for b in BETAS])
        ax.set_xlabel("entropy coefficient  $\\beta$")
        plotstyle.panel_title(
            ax, plotstyle.BASELINE_LABELS[bl], loc="left", fontsize=12
        )
        for x, v in zip(xs - width / 2, within_m):
            ax.annotate(f"{v:.2f}", xy=(x, v), xytext=plotstyle.off(0, 3),
                        textcoords="offset points", ha="center",
                        va="bottom" if paper else "baseline",
                        rotation=90 if paper else 0,
                        fontsize=plotstyle.fs(8.5),
                        color=plotstyle.SERIES[0], fontweight="bold")

    axes[0].set_ylabel("mean pairwise Hamming\n(of the final peptides)")
    axes[0].set_ylim(0, 9.6)
    axes[0].annotate(("random 9-mers = " if paper else
                      "independent random 9-mers = ") + str(RANDOM_HAMMING),
                     xy=(-0.45, RANDOM_HAMMING), xytext=plotstyle.off(0, 4),
                     textcoords="offset points", fontsize=plotstyle.fs(8.5),
                     color=plotstyle.TEXT_SECONDARY)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.21 if paper else -0.155),
                   ncol=2)

    plotstyle.note(
        fig, 0.012, -0.055,
        "At $\\beta \\leq 0.01$ the within-start bars nearly vanish: 64 episodes "
        "from one start state collapse onto a handful of distinct peptides (a "
        "unique fraction of\n0.03-0.10). The policy has learned an almost "
        "deterministic map from start state to endpoint. "
        "All of the apparent diversity in the orange bars is inherited from the "
        "start states, which are 8.55 Hamming apart before the policy acts.\n"
        "Only at $\\beta \\geq 0.05$ does the policy itself become stochastic. "
        "Error bars are min-max over 3 seeds. Measured from saved weights, so no "
        "training budget was spent on it.",
    )
    plotstyle.figure_title(
        fig,
        "Supplemental experiment 2: diversity from a FIXED start state -- below "
        "$\\beta = 0.05$ the policy nearly collapses to one peptide per start",
        x=0.012, fontsize=14,
    )
    fig.tight_layout(rect=plotstyle.rect((0, 0, 1, 0.92)))
    out_dir = FIGS / "paper" if plotstyle.is_paper() else FIGS
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("fig8_fixed_start_diversity" + plotstyle.ext())
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    plotstyle.bind_caption(out.name)
    if plotstyle.is_paper():
        plotstyle.write_captions(out_dir / "captions_fig8.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
