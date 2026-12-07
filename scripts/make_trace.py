"""Level 3: one episode, every number, with the term-sheet name on each quantity.

    source env.sh
    python scripts/make_trace.py   # defaults to the entropy-sweep checkpoint

Produces three artefacts in results/figures/ and the repo root:

  walkthrough_forward_pass.png   ONE step: state -> embedding -> hidden -> two heads ->
                          sampled action. Real activations from a trained policy.
  walkthrough_episode_trace.png  ALL steps: the peptide evolving, the representation
                          recomputed at each step, and the credit-assignment
                          arithmetic that turns one score into five gradients.
  LEVEL3_TRACE.md         the same numbers as tables, with the term mapping.

Every label in square brackets on these figures is a term defined in
TERM_SHEET.md, so the figure and the glossary can be read side by side.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import AMINO_ACIDS, plotstyle
from pep_reinforce.env import MutationEnv
from pep_reinforce.oracle import MHCflurryOracle
from pep_reinforce.policy import FactorizedPolicy
from pep_reinforce.trace import EpisodeTrace, StepTrace, rescore, trace_episode

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The walkthrough figures live in their own folder: they explain the method rather
# than reporting a result, and keeping them apart makes that legible at a glance.
FIGS = ROOT / "results" / "figures" / "walkthrough"
DOCS = ROOT / "docs"

TERM_BG = "#eef4fc"


# --------------------------------------------------------------------------- #
# small drawing helpers
# --------------------------------------------------------------------------- #


def term(ax, text: str, loc: str = "right") -> None:
    """Stamp the TERM_SHEET.md name for whatever this panel shows."""
    ax.annotate(
        f"[{text}]",
        xy=(1.0 if loc == "right" else 0.0, 1.02),
        xycoords="axes fraction",
        ha="right" if loc == "right" else "left",
        va="bottom",
        fontsize=9.5,
        family="monospace",
        color="#0f4a96",
        bbox=dict(boxstyle="round,pad=0.3", fc=TERM_BG, ec="none"),
    )


def letter_row(ax, letters: str, highlight: int | None, title: str) -> None:
    """The peptide as nine labelled cells. Highlight marks the mutated position."""
    import matplotlib.patches as mpatches

    n = len(letters)
    ax.set_xlim(-0.1, n + 0.1)
    ax.set_ylim(-0.7, 1.1)
    for i, letter in enumerate(letters):
        chosen = highlight is not None and i == highlight
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (i + 0.06, 0.04),
                0.88,
                0.9,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc=plotstyle.HIGHLIGHT if chosen else "#f4f8fd",
                ec=plotstyle.HIGHLIGHT if chosen else "#c9d9ee",
                lw=1.6 if chosen else 1.0,
            )
        )
        ax.text(
            i + 0.5,
            0.49,
            letter,
            ha="center",
            va="center",
            fontsize=15,
            family="monospace",
            fontweight="bold",
            color="#ffffff" if chosen else plotstyle.TEXT_PRIMARY,
        )
        ax.text(
            i + 0.5,
            -0.34,
            f"P{i + 1}",
            ha="center",
            va="center",
            fontsize=9,
            color=plotstyle.HIGHLIGHT if chosen else plotstyle.TEXT_SECONDARY,
            fontweight="bold" if chosen else "normal",
        )
    ax.set_title(title, loc="left")
    ax.axis("off")


def strip(ax, values: np.ndarray, title: str, cmap, vmin=None, vmax=None):
    """A 1 x N activation vector as a single row of cells."""
    img = ax.imshow(
        values[None, :], aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
        interpolation="nearest",
    )
    ax.set_yticks([])
    ax.set_title(title, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    return img


def colourbar(fig, img, ax, label: str) -> None:
    cbar = fig.colorbar(img, ax=ax, pad=0.012, fraction=0.025)
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)


# --------------------------------------------------------------------------- #
# figure 7 -- one forward pass
# --------------------------------------------------------------------------- #


def fig_forward_pass(step: StepTrace, trace: EpisodeTrace, out: pathlib.Path) -> None:
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    seq_cmap = plotstyle.sequential_cmap()
    div_cmap = plotstyle.diverging_cmap()

    fig = plt.figure(figsize=(13.5, 11.6))
    gs = GridSpec(
        7,
        12,
        figure=fig,
        height_ratios=[0.62, 1.55, 0.42, 0.42, 1.95, 0.34, 1.05],
        hspace=1.05,
        wspace=0.75,
        left=0.055,
        right=0.945,
        top=0.935,
        bottom=0.035,
    )

    chosen_letter = AMINO_ACIDS[step.chosen_aa]
    old_letter = step.peptide_before[step.chosen_pos]

    # -- 1. the state ------------------------------------------------------- #
    ax = fig.add_subplot(gs[0, 0:7])
    letter_row(
        ax,
        step.peptide_before,
        step.chosen_pos,
        f"1.  The state: a 9-mer, plus how many mutations are left",
    )
    term(ax, "state  s_t", loc="left")

    ax_step = fig.add_subplot(gs[0, 8:12])
    ax_step.set_xlim(-0.1, len(step.step_onehot) + 0.1)
    ax_step.set_ylim(-0.7, 1.1)
    for i, v in enumerate(step.step_onehot):
        on = v > 0.5
        ax_step.add_patch(
            mpatches.FancyBboxPatch(
                (i + 0.08, 0.04), 0.84, 0.9,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc="#257de0" if on else "#f4f8fd",
                ec="#257de0" if on else "#c9d9ee", lw=1.2,
            )
        )
        ax_step.text(
            i + 0.5, 0.49, f"{int(v)}", ha="center", va="center", fontsize=11,
            family="monospace",
            color="#ffffff" if on else plotstyle.TEXT_SECONDARY,
        )
        ax_step.text(
            i + 0.5, -0.34, f"t={i}", ha="center", va="center", fontsize=8.5,
            color="#257de0" if on else plotstyle.TEXT_SECONDARY,
        )
    ax_step.set_title(
        f"step counter, one-hot (t = {step.t}, so {trace.steps[0].step_onehot.size - 1 - step.t} "
        f"mutation{'s' if step.t != 4 else ''} left)",
        loc="left", fontsize=11,
    )
    ax_step.axis("off")

    # -- 2. the embedding --------------------------------------------------- #
    ax = fig.add_subplot(gs[1, 0:12])
    lim = float(np.abs(step.embedding).max())
    img = ax.imshow(
        step.embedding, aspect="auto", cmap=div_cmap, vmin=-lim, vmax=lim,
        interpolation="nearest",
    )
    ax.set_yticks(range(9))
    ax.set_yticklabels(
        [f"P{i + 1}  {c}" for i, c in enumerate(step.peptide_before)],
        family="monospace", fontsize=10,
    )
    ax.set_xlabel(
        "embedding dimension (32)        one row per position; the same letter "
        "anywhere in the peptide gets the same 32 numbers",
        fontsize=10,
    )
    ax.set_title(
        "2.  Each residue is looked up in a learned table:  nn.Embedding(20, 32)  ->  (9, 32)",
        loc="left",
    )
    term(ax, "learned representation")
    ax.add_patch(
        mpatches.Rectangle(
            (-0.5, step.chosen_pos - 0.5), 32, 1, fill=False,
            ec=plotstyle.HIGHLIGHT, lw=2.2, zorder=5,
        )
    )
    ax.grid(False)
    colourbar(fig, img, ax, "weight")

    # -- 3. flatten + concat ------------------------------------------------ #
    ax = fig.add_subplot(gs[2, 0:12])
    flat = np.concatenate([step.embedding.flatten(), step.step_onehot])
    img = strip(
        ax, flat,
        "3.  Flatten to 288, then glue the step counter on the end  ->  294 numbers",
        div_cmap, vmin=-lim, vmax=lim,
    )
    ax.axvline(287.5, color=plotstyle.TEXT_PRIMARY, lw=1.6)
    ax.set_xticks([144, 291])
    ax.set_xticklabels(["288 = 9 x 32 embedding", "6 = step"], fontsize=9)
    ax.tick_params(length=0)
    term(ax, "network input")

    # -- 4. the trunk ------------------------------------------------------- #
    ax = fig.add_subplot(gs[3, 0:12])
    img = strip(
        ax, step.hidden,
        "4.  One hidden layer:  Linear(294 -> 128) + ReLU.  Both heads read THIS vector",
        seq_cmap, vmin=0.0,
    )
    n_dead = int((step.hidden == 0).sum())
    ax.set_xlabel(
        f"hidden unit (128)        ReLU, so nothing is negative: {n_dead} of 128 "
        f"units are exactly 0 on this state; max {step.hidden.max():.2f}",
        fontsize=10,
    )
    term(ax, "shared trunk  h_t")
    colourbar(fig, img, ax, "activation")

    # -- 5a. position head -------------------------------------------------- #
    ax = fig.add_subplot(gs[4, 0:4])
    colours = [
        plotstyle.HIGHLIGHT if i == step.chosen_pos else "#257de0" for i in range(9)
    ]
    ax.bar(
        range(9), step.pos_probs, color=colours, width=0.74,
        clip_on=False,
    )
    ax.set_xticks(range(9))
    ax.set_xticklabels([f"P{i + 1}" for i in range(9)], fontsize=9)
    ax.set_ylabel("probability")
    ax.set_ylim(0, max(0.35, step.pos_probs.max() * 1.62))
    ax.set_title("5.  Head one: WHICH position?", loc="left")
    term(ax, "pi(p | s_t)")
    ax.annotate(
        f"sampled P{step.chosen_pos + 1}\np = {step.pos_probs[step.chosen_pos]:.3f}",
        xy=(step.chosen_pos, step.pos_probs[step.chosen_pos]),
        xytext=(0, 11), textcoords="offset points",
        ha="center", fontsize=10, fontweight="bold", color=plotstyle.HIGHLIGHT,
    )
    ax.axhline(1 / 9, color=plotstyle.TEXT_SECONDARY, ls=":", lw=1.4, zorder=1)
    ax.annotate(
        "uniform = 1/9", xy=(8.6, 1 / 9), xytext=(0, 4), textcoords="offset points",
        ha="right", fontsize=8.5, color=plotstyle.TEXT_SECONDARY,
    )

    # -- 5b. residue head --------------------------------------------------- #
    ax = fig.add_subplot(gs[4, 4:12])
    probs = step.aa_probs.copy()
    img = ax.imshow(
        probs, aspect="auto", cmap=seq_cmap, vmin=0.0,
        vmax=float(probs.max()), interpolation="nearest",
    )
    # Illegal actions are painted over, not left to read as "very unlikely":
    # their probability is exactly zero, which is a different statement.
    for i in range(9):
        j = int(np.flatnonzero(~step.action_mask[i])[0])
        ax.add_patch(
            mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1, fc=plotstyle.MASKED, ec="#ffffff",
                lw=1.0, hatch="///", zorder=4,
            )
        )
    ax.add_patch(
        mpatches.Rectangle(
            (-0.5, step.chosen_pos - 0.5), 20, 1, fill=False,
            ec=plotstyle.HIGHLIGHT, lw=2.2, zorder=5,
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (step.chosen_aa - 0.5, step.chosen_pos - 0.5), 1, 1, fill=False,
            ec=plotstyle.HIGHLIGHT, lw=3.0, zorder=6,
        )
    )
    ax.set_xticks(range(20))
    ax.set_xticklabels(list(AMINO_ACIDS), family="monospace", fontsize=9.5)
    ax.set_yticks(range(9))
    ax.set_yticklabels([f"P{i + 1}" for i in range(9)], fontsize=9)
    ax.set_title("6.  Head two: WHICH residue?", loc="left")
    term(ax, "pi(c | s_t, p)  +  action mask")
    ax.grid(False)
    colourbar(fig, img, ax, "probability")
    ax_note = fig.add_subplot(gs[5, 4:12])
    ax_note.axis("off")
    ax_note.text(
        0.0, 0.5,
        f"one row per position, but only the sampled row is ever used -- the other "
        f"eight are computed and discarded\n"
        f"hatched = the residue already there, masked to logit $-\\infty$, "
        f"so probability is exactly 0 (9 of 180 cells)\n"
        f"orange row = the sampled position P{step.chosen_pos + 1}; "
        f"orange cell = the sampled residue {chosen_letter} "
        f"(p = {step.aa_probs[step.chosen_pos, step.chosen_aa]:.3f})",
        transform=ax_note.transAxes, fontsize=9.5,
        color=plotstyle.TEXT_SECONDARY, va="center", ha="left",
    )

    # -- 6. the action and its bookkeeping ---------------------------------- #
    ax = fig.add_subplot(gs[6, 0:12])
    ax.axis("off")
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.012,rounding_size=0.02",
            fc="#fafbfd", ec="#d9e2ee", lw=1.0, transform=ax.transAxes,
            clip_on=False,
        )
    )
    ax.set_title(
        "7.  The action, and the two numbers the gradient needs", loc="left"
    )
    lines = [
        (
            f"$a_t = (p, c) = ({step.chosen_pos}, {step.chosen_aa})$"
            f"   =   substitute {old_letter}$\\rightarrow${chosen_letter} at P{step.chosen_pos + 1}",
            "[action]",
        ),
        (
            f"$\\log \\pi_\\theta(a_t \\mid s_t) = \\log \\pi(p) + \\log \\pi(c \\mid p)"
            f" = ({step.logp_pos:.3f}) + ({step.logp_aa:.3f}) = {step.logp:.3f}$",
            "[log-prob: the only term theta appears in]",
        ),
        (
            f"$H_t = H(p) + H(c \\mid p) = {step.entropy_pos:.3f} + "
            f"{step.entropy_aa:.3f} = {step.entropy:.3f}$"
            f"   (max $= \\log 9 + \\log 19 = 5.141$)",
            "[entropy: how undecided the policy still is]",
        ),
        (
            f"$s_{{t+1}}$ = {step.peptide_after}"
            + (
                f",   oracle score {step.score_after:.4f}"
                if np.isfinite(step.score_after)
                else ""
            )
            + (
                (
                    "   -> cleared 0.75, episode STOPS early"
                    if np.isfinite(step.score_after)
                    and step.score_after > 0.75
                    and step.t < trace.steps[0].step_onehot.size - 2
                    else "   -> last of the 5 allowed mutations, episode ENDS"
                )
                if step.terminated
                else "   -> still below 0.75, keep mutating"
            ),
            "[next state]",
        ),
    ]
    for i, (text, tag) in enumerate(lines):
        y = 0.84 - i * 0.235
        ax.text(0.022, y, text, fontsize=12.5, va="center", transform=ax.transAxes)
        ax.text(
            0.985, y, tag, fontsize=9.5, va="center", ha="right",
            family="monospace", color="#0f4a96", transform=ax.transAxes,
        )

    fig.suptitle(
        f"One forward pass of the policy, step t = {step.t} of a real episode"
        f"   ({62781:,} parameters, 6.3 ms per update)",
        x=0.055, ha="left", fontsize=15, fontweight="bold",
    )
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# figure 8 -- the whole episode
# --------------------------------------------------------------------------- #


def fig_episode_trace(
    trace: EpisodeTrace,
    baseline: float,
    baseline_label: str,
    cell: str,
    out: pathlib.Path,
) -> None:
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    seq_cmap = plotstyle.sequential_cmap()
    n = trace.length
    states = [s.peptide_before for s in trace.steps] + [trace.steps[-1].peptide_after]
    # Which position changed to PRODUCE each state. None for the start state.
    changed: list[int | None] = [None] + [s.chosen_pos for s in trace.steps]

    fig = plt.figure(figsize=(13.5, 11.8))
    gs = GridSpec(
        5,
        12,
        figure=fig,
        height_ratios=[2.35, 1.15, 0.36, 1.5, 1.45],
        hspace=0.62,
        wspace=0.95,
        left=0.055,
        right=0.945,
        top=0.935,
        bottom=0.035,
    )

    # -- A. the peptide evolving -------------------------------------------- #
    ax = fig.add_subplot(gs[0, 0:12])
    rows = len(states)
    ax.set_xlim(0, 26)
    ax.set_ylim(-0.6, rows + 0.3)
    ax.axis("off")
    ax.set_title(
        "A.  The trajectory: one mutation per step, scored after every mutation",
        loc="left",
    )
    term(ax, "trajectory  s_0, a_0, s_1, ... , s_T")

    # Column header. P2 and P9 are the B- and F-pocket anchors; this episode
    # happens to build both, which is the motif result in miniature.
    for i in range(9):
        anchor = i in (1, 8)
        ax.text(
            2.05 + i * 1.02, rows + 0.02, f"P{i + 1}", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold" if anchor else "normal",
            color=plotstyle.HIGHLIGHT if anchor else plotstyle.TEXT_SECONDARY,
        )
    ax.text(
        11.3, rows + 0.02, "P2 and P9 are the known HLA-A*02:01 anchors",
        fontsize=9.5, va="bottom", color=plotstyle.HIGHLIGHT,
    )

    for r, (peptide, pos) in enumerate(zip(states, changed)):
        y = rows - 1 - r
        ax.text(
            0.0, y + 0.42, f"$s_{r}$", fontsize=12, va="center", ha="left",
        )
        for i, letter in enumerate(peptide):
            hot = pos is not None and i == pos
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (1.6 + i * 1.02, y + 0.06), 0.9, 0.78,
                    boxstyle="round,pad=0,rounding_size=0.1",
                    fc=plotstyle.HIGHLIGHT if hot else "#f4f8fd",
                    ec=plotstyle.HIGHLIGHT if hot else "#c9d9ee",
                    lw=1.5 if hot else 1.0,
                )
            )
            ax.text(
                2.05 + i * 1.02, y + 0.45, letter, ha="center", va="center",
                fontsize=13.5, family="monospace", fontweight="bold",
                color="#ffffff" if hot else plotstyle.TEXT_PRIMARY,
            )
        if r == 0:
            ax.text(
                11.3, y + 0.45,
                "start state: a uniformly random 9-mer, not scored",
                fontsize=10, va="center", color=plotstyle.TEXT_SECONDARY,
            )
        else:
            step = trace.steps[r - 1]
            old = states[r - 1][step.chosen_pos]
            new = peptide[step.chosen_pos]
            final = r == rows - 1
            ax.text(
                11.3, y + 0.45,
                f"$a_{{{step.t}}}=({step.chosen_pos},{step.chosen_aa})$: "
                f"{old}$\\rightarrow${new} at P{step.chosen_pos + 1}",
                fontsize=10.5, va="center",
            )
            ax.text(
                18.6, y + 0.45,
                f"score {step.score_after:.4f}",
                fontsize=10.5, va="center", family="monospace",
                fontweight="bold" if final else "normal",
                color=plotstyle.HIGHLIGHT if final else plotstyle.TEXT_SECONDARY,
            )
            ax.text(
                22.3, y + 0.45,
                (
                    f"$r_{{{step.t}}} = R = {step.reward:.4f}$"
                    if final
                    else f"$r_{{{step.t}}} = 0$"
                ),
                fontsize=10.5, va="center",
                color=plotstyle.HIGHLIGHT if final else plotstyle.TEXT_SECONDARY,
            )

    for r in range(1, rows):
        y = rows - 1 - r
        ax.annotate(
            "", xy=(6.0, y + 0.92), xytext=(6.0, y + 1.02),
            arrowprops=dict(arrowstyle="-|>", color="#9ab4d6", lw=1.2),
        )

    ax.text(
        1.6, -0.34,
        "Nine columns = the nine positions. Orange = the residue that step changed. "
        f"The reward is 0 everywhere but the last step "
        f"($\\gamma = 1$, so the return $R$ = that one score).",
        fontsize=9.5, color=plotstyle.TEXT_SECONDARY, va="center",
    )

    # -- B. the representation at each step --------------------------------- #
    ax = fig.add_subplot(gs[1, 0:12])
    hidden = np.stack([s.hidden for s in trace.steps])
    img = ax.imshow(
        hidden, aspect="auto", cmap=seq_cmap, vmin=0.0, interpolation="nearest",
    )
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"$h_{s.t}$" for s in trace.steps], fontsize=11)
    ax.set_xlabel("hidden unit (128)", fontsize=10)
    ax.set_title(
        "B.  The representation the heads read, at each step of this same episode",
        loc="left",
    )
    term(ax, "shared trunk  h_t")
    ax.grid(False)
    colourbar(fig, img, ax, "activation")
    drift = [
        float(np.abs(hidden[i] - hidden[i - 1]).mean()) for i in range(1, n)
    ]
    ax_note = fig.add_subplot(gs[2, 0:12])
    ax_note.axis("off")
    ax_note.text(
        0.0, 0.5,
        "Nothing is carried between steps. The policy is MEMORYLESS: $h_t$ is "
        "recomputed from $(s_t, t)$ alone, so these rows differ only because the "
        "peptide and the step counter did.\n"
        f"Mean absolute change from one row to the next: "
        f"{', '.join(f'{d:.3f}' for d in drift)}  -- one substitution out of nine "
        "moves the whole 128-d vector a little, not one unit a lot.",
        transform=ax_note.transAxes, fontsize=9.5,
        color=plotstyle.TEXT_SECONDARY, va="center", ha="left",
    )

    # -- C. per-step log-prob, entropy, score ------------------------------- #
    xs = np.arange(n)
    labels = [f"t={s.t}" for s in trace.steps]

    ax = fig.add_subplot(gs[3, 0:4])
    ax.bar(xs, [s.logp for s in trace.steps], color="#257de0", width=0.68)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("$\\log \\pi_\\theta(a_t \\mid s_t)$")
    ax.set_ylim(min(np.log(1 / 171) * 1.05, min(s.logp for s in trace.steps) * 1.15), 0)
    ax.set_title("C.  How likely was each action?", loc="left")
    term(ax, "log-prob")
    ax.axhline(
        np.log(1 / 171), color=plotstyle.TEXT_SECONDARY, ls=":", lw=1.4, zorder=1
    )
    ax.annotate(
        "uniform over 171 legal actions",
        xy=(-0.45, np.log(1 / 171)), xytext=(0, 5), textcoords="offset points",
        ha="left", fontsize=8.5, color=plotstyle.TEXT_SECONDARY,
    )
    ax.axhline(0, color=plotstyle.TEXT_SECONDARY, lw=0.8)

    ax = fig.add_subplot(gs[3, 4:8])
    ax.bar(xs, [s.entropy for s in trace.steps], color="#257de0", width=0.68)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("$H_t$  (nats)")
    ax.set_ylim(0, 5.5)
    ax.set_title("D.  How undecided was it?", loc="left")
    term(ax, "entropy")
    ax.axhline(5.141, color=plotstyle.TEXT_SECONDARY, ls=":", lw=1.4, zorder=1)
    ax.annotate(
        "max: $\\log 9 + \\log 19$",
        xy=(-0.45, 5.141), xytext=(0, -13), textcoords="offset points",
        ha="left", fontsize=8.5, color=plotstyle.TEXT_SECONDARY,
    )

    ax = fig.add_subplot(gs[3, 8:12])
    scores = [s.score_after for s in trace.steps]
    ax.plot(xs, scores, color="#257de0", marker="o", zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("presentation score")
    ax.set_ylim(0, 1.05)
    ax.set_title("E.  The oracle, step by step", loc="left")
    term(ax, "reward oracle")
    ax.axhline(0.75, color=plotstyle.HIGHLIGHT, ls="--", lw=1.6, zorder=2)
    ax.annotate(
        "success threshold 0.75",
        xy=(-0.4, 0.75), xytext=(0, 6), textcoords="offset points",
        ha="left", fontsize=8.5, color=plotstyle.HIGHLIGHT,
    )
    ax.annotate(
        f"{scores[-1]:.3f}",
        xy=(xs[-1], scores[-1]), xytext=(-11, -9), textcoords="offset points",
        ha="right", va="top", fontsize=10, fontweight="bold", color="#257de0",
    )

    # -- F. credit assignment ----------------------------------------------- #
    ax = fig.add_subplot(gs[4, 0:12])
    ax.axis("off")
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.012,rounding_size=0.02",
            fc="#fafbfd", ec="#d9e2ee", lw=1.0, transform=ax.transAxes,
            clip_on=False,
        )
    )
    ax.set_title(
        "F.  Turning one score into a gradient for all "
        f"{n} actions", loc="left",
    )
    adv = trace.terminal_reward - baseline
    total_logp = trace.total_logp
    mean_h = float(np.mean([s.entropy for s in trace.steps]))
    lines = [
        (
            f"$R = {trace.terminal_reward:.4f}$   "
            f"(the score of $s_{{{n}}}$; $\\gamma = 1$ and every earlier reward is 0, "
            "so the return of EVERY step of this episode is the same number)",
            "[return]",
        ),
        (
            f"$b = {baseline:.4f}$   ({baseline_label})",
            "[baseline]",
        ),
        (
            f"$A_{{t}} = R - b = {trace.terminal_reward:.4f} - {baseline:.4f} = "
            f"{adv:+.4f}$   for all $t$   -- "
            + (
                "above average, so push these actions UP"
                if adv > 0
                else "below average, so push these actions DOWN"
            ),
            "[advantage]",
        ),
        (
            f"this episode's contribution to the loss:  "
            f"$-\\left(\\sum_t \\log \\pi_\\theta\\right)\\!\\cdot A"
            f" - \\beta \\bar{{H}}"
            f" = -({total_logp:.3f})({adv:+.4f}) - \\beta({mean_h:.3f})"
            f" = {-total_logp * adv:+.4f} - \\beta({mean_h:.3f})$",
            "[per-episode loss]",
        ),
        (
            f"cost: {trace.oracle_calls} oracle calls for this episode "
            + (
                f"(stopped at t={n - 1}, {5 - n} step{'s' if 5 - n != 1 else ''} "
                "of the budget unspent)"
                if trace.early_stopped
                else "(ran the full horizon)"
            )
            ,
            "[oracle calls]",
        ),
    ]
    for i, (text, tag) in enumerate(lines):
        y = 0.88 - i * 0.19
        ax.text(0.022, y, text, fontsize=12, va="center", transform=ax.transAxes)
        ax.text(
            0.985, y, tag, fontsize=9.5, va="center", ha="right",
            family="monospace", color="#0f4a96", transform=ax.transAxes,
        )

    fig.suptitle(
        f"One episode end to end, from the trained policy of cell {cell}",
        x=0.055, ha="left", fontsize=15, fontweight="bold",
    )
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# the markdown companion
# --------------------------------------------------------------------------- #


def write_markdown(
    trace: EpisodeTrace,
    baseline: float,
    baseline_label: str,
    cell: str,
    start: str,
    out: pathlib.Path,
) -> None:
    n = trace.length
    adv = trace.terminal_reward - baseline
    rows = [
        "# Level 3 — one episode, every number",
        "",
        "Generated by `scripts/make_trace.py` from the trained policy in",
        f"`results/entropy_sweep/checkpoints/{cell}.pt`. Companion figures:",
        "`results/figures/walkthrough/walkthrough_forward_pass.png` (one step, in full)",
        "and `results/figures/walkthrough/walkthrough_episode_trace.png` (all steps).",
        "",
        "Every bracketed label on those figures is a term defined in",
        "[TERM_SHEET.md](TERM_SHEET.md). This file is the same trace as tables, so a",
        "number on a slide can be checked against it.",
        "",
        "---",
        "",
        "## What is passed from step to step — and what is not",
        "",
        "This is the part most worth getting straight, because the figures make it",
        "look like more is flowing than actually is.",
        "",
        "**Passed between steps:** the peptide, and the step counter. That is all.",
        "",
        "**Not passed between steps:** every representation in the network. The",
        "embedding, the 294-vector, and the 128-d hidden vector `h_t` are *recomputed",
        "from scratch* at every step from `(s_t, t)`. There is no recurrent state, no",
        "memory, and nothing accumulates. An MLP sees each state as if for the first",
        "time — which is legitimate here because the peptide *is* the whole state:",
        "the environment is fully observed and Markov, so the history adds nothing a",
        "policy would want.",
        "",
        "**Accumulated across steps, but outside the network:** the log-probs and the",
        "entropies. Those are collected into Python lists during the rollout and only",
        "combined at the end, in the loss. They are bookkeeping for the gradient, not",
        "inputs to the next forward pass.",
        "",
        "| what | shape | recomputed each step? | term sheet |",
        "| --- | --- | --- | --- |",
        "| peptide + step counter | (9,) + scalar | — it IS the state | state `s_t` |",
        "| embedding | (9, 32) | yes | learned representation |",
        "| flattened input | (294,) | yes | network input |",
        "| hidden `h_t` | (128,) | yes | shared trunk |",
        "| position logits | (9,) | yes | `π(p \\| s_t)` |",
        "| residue logits | (9, 20) | yes | `π(c \\| s_t, p)` |",
        "| `log π_θ(a_t \\| s_t)` | scalar | kept in a list | log-prob |",
        "| `H_t` | scalar | kept in a list | entropy |",
        "",
        "---",
        "",
        f"## The episode",
        "",
        f"- **Cell**: `{cell}` — {baseline_label}",
        f"- **Start state** `s_0`: `{start}` (a uniformly random 9-mer; *not* scored)",
        f"- **Length**: {n} step{'s' if n != 1 else ''} of a 5-step horizon"
        + (" — early-stopped" if trace.early_stopped else " — ran the full horizon"),
        f"- **Oracle calls**: {trace.oracle_calls}",
        f"- **Return** `R`: {trace.terminal_reward:.4f}",
        "",
        "### Step by step",
        "",
        "| t | `s_t` | action `a_t = (p, c)` | meaning | `s_t+1` | score | `r_t` |"
        " `log π_θ` | `H_t` |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in trace.steps:
        old = s.peptide_before[s.chosen_pos]
        new = AMINO_ACIDS[s.chosen_aa]
        rows.append(
            f"| {s.t} | `{s.peptide_before}` | "
            f"({s.chosen_pos}, {s.chosen_aa}) | "
            f"{old}→{new} at P{s.chosen_pos + 1} | "
            f"`{s.peptide_after}` | {s.score_after:.4f} | {s.reward:.4f} | "
            f"{s.logp:.3f} | {s.entropy:.3f} |"
        )

    rows += [
        "",
        "`r_t` is 0 at every step but the last. With γ = 1 and a terminal-only",
        "reward, the return of *every* step in this episode is the same number, `R`.",
        "That is the credit-assignment problem in one line: five actions, one score,",
        "no information about which of them helped.",
        "",
        "### The factorized action, step by step",
        "",
        "`log π_θ(a_t | s_t)` is a sum of two log-probs because the action is a pair.",
        "",
        "| t | `π(p)` for the sampled p | `log π(p)` | `π(c \\| p)` | `log π(c \\| p)` |"
        " sum = `log π_θ(a_t \\| s_t)` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in trace.steps:
        rows.append(
            f"| {s.t} | {s.pos_probs[s.chosen_pos]:.4f} | {s.logp_pos:.3f} | "
            f"{s.aa_probs[s.chosen_pos, s.chosen_aa]:.4f} | {s.logp_aa:.3f} | "
            f"{s.logp:.3f} |"
        )

    rows += [
        "",
        "### Credit assignment",
        "",
        f"| quantity | value | where it comes from |",
        "| --- | --- | --- |",
        f"| `R` (return) | {trace.terminal_reward:.4f} | the oracle's score of the "
        "final peptide |",
        f"| `b` (baseline) | {baseline:.4f} | {baseline_label} |",
        f"| `A_t = R - b` (advantage) | {adv:+.4f} | the same for all {n} steps |",
        f"| `Σ_t log π_θ` | {trace.total_logp:.3f} | the log-probs above, summed |",
        f"| `-(Σ_t log π_θ)·A` | {-trace.total_logp * adv:+.4f} | this episode's "
        "policy-gradient term in the loss |",
        "",
        f"The sign is what matters. `A = {adv:+.4f}` is "
        + ("positive" if adv > 0 else "negative")
        + ", so the update "
        + (
            "raises the probability of the actions this episode took."
            if adv > 0
            else "lowers the probability of the actions this episode took."
        ),
        "",
        "This is exactly the mechanism behind the `none` failure in",
        "[RESULTS.md](../RESULTS.md) finding 2: with `b = 0` the advantage is `R`, the",
        "reward is never negative, so **every** episode's update can only push its own",
        "actions up. Nothing ever gets pushed down, and the policy drifts.",
        "",
        "### Masking, checked",
        "",
        "At every step 9 of the 180 (position, residue) cells are illegal — the residue",
        "already present at each position. Those logits are set to `-inf`, so:",
        "",
        "| t | legal actions | max probability assigned to an illegal action |",
        "| --- | --- | --- |",
    ]
    for s in trace.steps:
        illegal = s.aa_probs[~s.action_mask]
        rows.append(
            f"| {s.t} | {int(s.action_mask.sum())} | "
            f"{float(illegal.max()) if illegal.size else 0.0:.1e} |"
        )
    rows += [
        "",
        "Exactly zero, not merely small. That is the difference between masking and",
        "penalising, and it is why the policy can never waste a step on a no-op.",
        "",
    ]
    out.write_text("\n".join(rows) + "\n")
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #


def pick_episode(policy, oracle, cfg, starts: list[str], max_seeds: int = 40):
    """Find an episode worth walking through: successful, and at least 3 steps long.

    Episode length is **start-dependent**, not fixed. A converged policy clears the
    bar in a single mutation from a start that already carries good anchor residues,
    and needs four or five from one that does not. A one-step episode is the most
    flattering trace and the least instructive -- it hides the credit-assignment
    problem entirely, since there is only one action to credit. A failed episode
    teaches the wrong sign for the advantage.

    So: scan the fixed probe starts in their canonical order, and within each one
    scan seeds in order, taking the first episode that is both successful and at
    least 3 steps long. Deterministic and reproducible -- the start is selected by a
    stated rule, not chosen by eye. Falls back to the longest successful episode
    seen, then to the very first episode, so this always returns something.
    """
    best = None
    first = None
    for start in starts:
        env = MutationEnv(
            oracle=oracle,
            n_steps=cfg["n_steps"],
            success_threshold=cfg["success_threshold"],
            early_stop_threshold=cfg["early_stop_threshold"],
            start_peptides=[start],
        )
        for seed in range(max_seeds):
            trace = trace_episode(policy, env, start, seed=seed)
            if first is None:
                first = (start, seed, trace)
            success = trace.terminal_reward > cfg["success_threshold"]
            if success and trace.length >= 3:
                return start, seed, trace
            if success and (best is None or trace.length > best[2].length):
                best = (start, seed, trace)
    return best or first


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=str(
            ROOT / "results" / "entropy_sweep" / "checkpoints"
            / "moving_avg_e0.05_s0.pt"
        ),
    )
    parser.add_argument(
        "--run-csv",
        default=None,
        help="run log to read the converged baseline value from; "
        "default: the checkpoint's sibling CSV",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="start peptide; default: the first fixed-start probe peptide",
    )
    parser.add_argument("--seed", type=int, default=None, help="skip the search")
    parser.add_argument("--step", type=int, default=None,
                        help="which step the forward-pass figure shows; default: the last")
    args = parser.parse_args()

    import csv as _csv

    import torch

    ckpt_path = pathlib.Path(args.checkpoint)
    if not ckpt_path.exists():
        parser.error(
            f"no checkpoint at {ckpt_path}. Run scripts/submit_entropy_sweep.sbatch "
            "-- it is the experiment that saves policy weights."
        )
    payload = torch.load(ckpt_path, weights_only=False)
    cfg = payload["config"]
    cell = ckpt_path.stem

    policy = FactorizedPolicy(
        n_steps=cfg["n_steps"], embed_dim=cfg["embed_dim"], hidden=cfg["hidden"]
    )
    policy.load_state_dict(payload["policy"])
    policy.eval()

    # The converged baseline b, read from the run's own log rather than invented.
    run_csv = (
        pathlib.Path(args.run_csv)
        if args.run_csv
        else ckpt_path.parents[1] / "runs" / f"{cell}.csv"
    )
    baseline = 0.0
    baseline_label = "b = 0 (no baseline)"
    if cfg["baseline"] != "none" and run_csv.exists():
        with run_csv.open() as fh:
            last = list(_csv.DictReader(fh))[-1]
        baseline = float(last["baseline_value"])
        baseline_label = {
            "moving_avg": "moving average of the batch mean return, decay 0.9, "
            "at the end of training",
            "value": "the learned critic's mean V(s) over the final batch",
        }[cfg["baseline"]]

    from pep_reinforce.fixed_start import fixed_start_peptides

    oracle = MHCflurryOracle()
    starts = [args.start] if args.start else fixed_start_peptides(8)

    if args.seed is not None:
        start = starts[0]
        env = MutationEnv(
            oracle=oracle,
            n_steps=cfg["n_steps"],
            success_threshold=cfg["success_threshold"],
            early_stop_threshold=cfg["early_stop_threshold"],
            start_peptides=[start],
        )
        seed, trace = args.seed, trace_episode(policy, env, start, seed=args.seed)
    else:
        start, seed, trace = pick_episode(policy, oracle, cfg, starts)
    rescore(trace, oracle)

    print(
        f"cell {cell}  start {start}  seed {seed}  length {trace.length}  "
        f"R {trace.terminal_reward:.4f}  b {baseline:.4f}"
    )

    plotstyle.apply_style()
    FIGS.mkdir(parents=True, exist_ok=True)
    which = args.step if args.step is not None else trace.length - 1
    fig_forward_pass(trace.steps[which], trace, FIGS / "walkthrough_forward_pass.png")
    fig_episode_trace(
        trace, baseline, baseline_label, cell, FIGS / "walkthrough_episode_trace.png"
    )
    DOCS.mkdir(parents=True, exist_ok=True)
    write_markdown(
        trace, baseline, baseline_label, cell, start, DOCS / "LEVEL3_TRACE.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
