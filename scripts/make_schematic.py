"""Figure 1: the system diagram -- what loops, what is learned, what is fixed.

    source env.sh && python scripts/make_schematic.py                  # slides
    source env.sh && python scripts/make_schematic.py --style paper    # write-up

Deliberately high level. Every box is a thing you can point at and name; none of
them opens up into equations. The network's internals and a worked episode trace
are separate figures, so this one answers exactly one question: how do the pieces
fit together?

Colour carries ROLE, consistently, and only three roles exist:
  blue   = learned (its weights change)
  aqua   = environment / MDP rules (fixed)
  orange = the oracle (fixed, external, and the only thing that spends budget)

Layout rule that keeps it readable: no arrow crosses a box. The rollout loop is
routed ABOVE the top row, the terminal exit runs down the right edge, and the
parameter update runs up the middle, so every path has its own lane.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import plotstyle
from pep_reinforce.plotstyle import SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply_style

# Slide canvas. Every coordinate below is an axes fraction, so changing the canvas
# moves nothing -- only the type has to be rescaled to match, which is what SCALE
# does. That keeps "paper mode" a pure resize of one drawing rather than a second
# drawing that can drift from the first.
SLIDE_WIDTH_IN = 14.0
SLIDE_SIZE = (SLIDE_WIDTH_IN, 8.5)
SCALE = 1.0


def fs(points: float) -> float:
    """A font (or line) size in slide points, rescaled for the active canvas."""
    return points * SCALE

ROOT = pathlib.Path(__file__).resolve().parents[1]

LEARNED, ORACLE, ENV = SERIES[0], SERIES[1], SERIES[2]

TOP_Y, BOT_Y, H = 0.56, 0.10, 0.26


def box(ax, x, w, y, title, body, colour):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, H,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            linewidth=1.8, edgecolor=colour, facecolor=colour + "14",
        )
    )
    ax.text(x + w / 2, y + H - 0.045, title, ha="center", va="top",
            fontsize=fs(11), fontweight="bold", color=colour)
    # Centred in the lower part of the box. Anchoring this near the bottom edge is
    # what made an earlier version spill its text out of the boxes.
    ax.text(x + w / 2, y + 0.095, body, ha="center", va="center",
            fontsize=fs(9.5), color=TEXT_PRIMARY, linespacing=1.65)


def straight(ax, start, end, colour=None, lw=None):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=fs(16),
                        linewidth=lw if lw is not None else fs(1.7),
                        color=colour or TEXT_SECONDARY,
                        shrinkA=3, shrinkB=3)
    )


def main() -> int:
    global SCALE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    plotstyle.add_style_args(parser)
    args = parser.parse_args()
    apply_style(args.style, args.paper_width)

    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    # Resize, don't redraw: shrinking the canvas and the type by the same factor
    # reproduces the slide exactly at a smaller size, so no label can start
    # overflowing a box that it used to fit. The cost is that the type gets small
    # -- at 5.5 in the body text lands near 3.7 pt -- so main() says so out loud
    # rather than leaving the author to discover it in a PDF proof.
    size = SLIDE_SIZE
    if plotstyle.is_paper():
        SCALE = args.paper_width / SLIDE_WIDTH_IN
        size = (args.paper_width, SLIDE_SIZE[1] * SCALE)
        smallest = fs(9.0)
        if smallest < 6.0:
            print(
                f"note: at {args.paper_width:g} in wide the smallest label is "
                f"{smallest:.1f} pt, below the ~6 pt floor for print. This diagram "
                f"is laid out for a 14 in slide. Options: give it the full page "
                f"width (--paper-width 7 or more) and place it with \\begin"
                f"{{figure*}} or a rotated float, or shorten the box labels and "
                f"re-tune the layout for a column."
            )

    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.grid(False)

    # -- top row: the rollout ------------------------------------------------
    box(ax, 0.015, 0.19, TOP_Y, "State  $s_t$",
        "a 9-mer peptide\nKLFEWQTAV\n\nstart: uniform random", ENV)
    box(ax, 0.245, 0.21, TOP_Y, "Policy  $\\pi_\\theta$",
        "reads the peptide\nand the step number\n\npicks where, and what to", LEARNED)
    box(ax, 0.495, 0.21, TOP_Y, "Legal-action mask",
        "9 positions x 19 residues\n= 171 legal mutations\n\nno-ops are forbidden", ENV)
    box(ax, 0.745, 0.24, TOP_Y, "Environment",
        "substitute one residue,\nthen SCORE it\n\n1 oracle call per step", ENV)

    straight(ax, (0.205, TOP_Y + H / 2), (0.245, TOP_Y + H / 2))
    straight(ax, (0.455, TOP_Y + H / 2), (0.495, TOP_Y + H / 2))
    straight(ax, (0.705, TOP_Y + H / 2), (0.745, TOP_Y + H / 2))

    # -- the rollout loop, routed above the row so it crosses nothing --------
    ax.add_patch(
        FancyArrowPatch((0.865, TOP_Y + H), (0.110, TOP_Y + H),
                        arrowstyle="-|>", mutation_scale=16, linewidth=1.7,
                        # arc3 rad is applied in DISPLAY space, so on a 14x8.5in
                        # canvas a rad of 0.22 bows ~0.14 axes-units upward and
                        # collides with the subtitle. 0.10 clears it.
                        color=ENV, connectionstyle="arc3,rad=0.10",
                        shrinkA=4, shrinkB=4)
    )
    ax.text(0.487, 0.846,
            "if that score is $\\leq$ 0.75  and  $t < 5$,  loop again",
            ha="center", fontsize=fs(10.5), color=ENV, fontweight="bold")

    # -- right edge: the terminal exit ---------------------------------------
    straight(ax, (0.865, TOP_Y), (0.865, BOT_Y + H))
    ax.text(0.880, (TOP_Y + BOT_Y + H) / 2,
            "episode ends:\nscore > 0.75, or $t = 5$\n\nits LAST score is $R$\n"
            "~2.9-4.9 calls/episode",
            ha="left", va="center", fontsize=fs(9), color=TEXT_SECONDARY, linespacing=1.7)

    # -- bottom row: the learning step ---------------------------------------
    box(ax, 0.745, 0.24, BOT_Y, "MHCflurry oracle",
        "presentation score\nin $[0, 1]$\n\nconsulted at EVERY step", ORACLE)
    box(ax, 0.435, 0.25, BOT_Y, "Advantage  $R - b$",
        "$b$ = none, moving average,\nor learned value\n\nthis is what we ablate", LEARNED)
    box(ax, 0.115, 0.27, BOT_Y, "REINFORCE update",
        "$\\nabla J = \\sum_t \\nabla \\log \\pi_\\theta(a_t|s_t)\\,(R - b)$\n"
        "$+\\ \\beta \\cdot \\nabla H(\\pi)$\n\nall steps share the credit", LEARNED)

    straight(ax, (0.745, BOT_Y + H / 2), (0.685, BOT_Y + H / 2))
    straight(ax, (0.435, BOT_Y + H / 2), (0.385, BOT_Y + H / 2))

    # -- middle lane: parameters flow back up --------------------------------
    straight(ax, (0.300, BOT_Y + H), (0.300, TOP_Y), colour=LEARNED, lw=2.0)
    ax.text(0.315, (TOP_Y + BOT_Y + H) / 2, "update $\\theta$",
            fontsize=fs(10.5), color=LEARNED, fontweight="bold", va="center")

    # -- titles and legend ---------------------------------------------------
    ax.text(0.015, 0.995, "How one episode works", fontsize=fs(16),
            fontweight="bold", color=TEXT_PRIMARY, va="top")
    ax.text(0.015, 0.955,
            "64 episodes run in lockstep as one batch, so every peptide needing a "
            "score goes to the oracle in a single call.",
            fontsize=fs(10.5), color=TEXT_SECONDARY, va="top")

    for label, colour, x in (
        ("learned", LEARNED, 0.015),
        ("fixed rules of the MDP", ENV, 0.165),
        ("the oracle (spends budget)", ORACLE, 0.450),
    ):
        ax.plot([x, x + 0.022], [0.030, 0.030], color=colour, linewidth=fs(4),
                solid_capstyle="round")
        ax.text(x + 0.032, 0.030, label, fontsize=fs(10), va="center", color=TEXT_PRIMARY)

    figs = ROOT / "results" / "figures"
    out_dir = figs / "paper" if plotstyle.is_paper() else figs
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("fig1a_system_diagram" + plotstyle.ext())
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
