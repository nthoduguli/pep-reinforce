"""Every figure and table the deck needs, from results/ on disk.

    source env.sh && python scripts/make_figures.py                 # slides
    source env.sh && python scripts/make_figures.py --style paper    # write-up

Slide mode writes PNGs to results/figures/ and results/summary_table.csv, and
prints the markdown tables to paste into slides.

Paper mode writes vector PDFs to results/figures/paper/ and, alongside them,
captions.tex. The figures themselves carry no title and no explanatory note: that
text is a caption's job in a write-up, and a figure that also prints it inside the
image says the same thing twice, at a size the typesetter cannot control and in
pixels the reader cannot select, search or copy. Nothing is dropped in the move --
captions.tex holds every title and note as a ready-to-paste figure environment.

The one rule every learning curve here obeys: the x axis is CUMULATIVE ORACLE
CALLS, never the update index. Early stopping makes episode length
policy-dependent, so a config that converges fast takes fewer calls per update --
equal updates are not equal cost, and plotting against updates would silently hand
the win to whichever config happened to run longer episodes.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import AMINO_ACIDS, plotstyle
from pep_reinforce.plotstyle import (
    BASELINE_COLOURS,
    BASELINE_LABELS,
    BASELINE_ORDER,
    ENTROPY_COLOURS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_style,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Rebound by --results-dir, so the figures can be exercised against a scratch set of
# short runs without risking a name collision with the real grid output.
RUNS = ROOT / "results" / "runs"
REFS = ROOT / "results" / "references"
FIGS = ROOT / "results" / "figures"

HEADLINE_THRESHOLD = 0.75

# Figure numbers follow ORDER OF APPEARANCE in the write-up, not order of
# generation, so the number in a filename is the number a reader cites. 0.75 is
# the headline threshold; the 0.9 arm and the 50% target are supplementary.
#
# The map is written out rather than derived from a counter on purpose: a counter
# renumbers every later figure the moment a section moves, silently, and the
# citations in the text would still point at the old numbers.
FIGURE_NAMES = {
    # main, in report order
    ("budget_honest", 0.75, None): "fig2_budget_honest",
    ("learning_curves", 0.75, None): "fig3_learning_curves",
    ("calls_to", 0.75, 0.75): "fig4_calls_to_75pct",
    ("grad_variance_raw", 0.75, None): "fig5a_grad_variance_raw",
    ("grad_variance_scalefree", 0.75, None): "fig5b_grad_variance_scalefree",
    # fig1a system diagram -> make_schematic.py
    # fig6 entropy dose-response -> make_entropy_figure.py
    ("pooled_diversity", 0.75, None): "fig7_pooled_diversity",
    # fig8 fixed-start diversity -> make_diversity_figure.py
    ("anchor_motif", 0.75, None): "fig9_anchor_motif",
    # supplementary, in appendix order
    ("calls_to", 0.75, 0.50): "figS1_calls_to_50pct",
    ("learning_curves", 0.9, None): "figS2_learning_curves_t0.9",
    ("budget_honest", 0.9, None): "figS3_budget_honest_t0.9",
    ("calls_to", 0.9, 0.50): "figS4_calls_to_50pct_t0.9",
    ("calls_to", 0.9, 0.75): "figS5_calls_to_75pct_t0.9",
    ("grad_variance_raw", 0.9, None): "figS6a_grad_variance_raw_t0.9",
    ("grad_variance_scalefree", 0.9, None): "figS6b_grad_variance_scalefree_t0.9",
    ("pooled_diversity", 0.9, None): "figS7_pooled_diversity_t0.9",
    ("anchor_motif", 0.9, None): "figS8_anchor_motif_t0.9",
}


def figure_name(slug: str, threshold: float, target: float | None = None) -> str:
    """The report filename for one figure, or an unnumbered name off the record.

    A threshold the report does not cover (a scratch run against --results-dir,
    say) still gets written, just without a number: a figure number is a claim
    about where something sits in the write-up, and minting one for an ad-hoc run
    would make that claim falsely.
    """
    key = (slug, threshold, target)
    if key in FIGURE_NAMES:
        return FIGURE_NAMES[key] + ".png"
    parts = ["unnumbered", slug]
    if target is not None:
        parts.append(f"{target:.0%}".replace("%", "pct"))
    parts.append(f"t{threshold:g}")
    return "_".join(parts) + ".png"


ENTROPY_ORDER = [0.0, 0.01, 0.05]
SEEDS = [0, 1, 2]
DEFAULT_COEF = 0.01

# Canonical HLA-A*02:01 anchors, from the SYFPEITHI/IEDB consensus motif. P2 is the
# B-pocket anchor and P9 the F-pocket anchor; the predictor was never told these, so
# recovering them is evidence the policy found biology rather than a model artifact.
ANCHOR_MOTIF = {2: ["L", "M"], 9: ["V", "L"]}


# -- loading -----------------------------------------------------------------


def run_stem(baseline: str, coef: float, seed: int, threshold: float) -> str:
    stem = f"{baseline}_e{coef:g}_s{seed}"
    return stem if threshold == 0.75 else f"{stem}_t{threshold:g}"


def load_run(baseline: str, coef: float, seed: int, threshold: float) -> dict | None:
    path = RUNS / f"{run_stem(baseline, coef, seed, threshold)}.csv"
    if not path.exists():
        return None
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load_peptides(baseline: str, coef: float, seed: int, threshold: float) -> list[tuple[str, float]]:
    path = RUNS / f"{run_stem(baseline, coef, seed, threshold)}_peptides.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        return [(r["peptide"], float(r["score"])) for r in csv.DictReader(fh)]


def load_references() -> list[dict]:
    path = REFS / "summary.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def random_search_at(threshold: float) -> dict | None:
    """Re-score the saved random_search sample at an arbitrary threshold.

    Legitimate precisely because random_search never halts early: its sample of
    peptides is drawn the same way whatever bar we later apply, so re-thresholding
    it is just counting. The same move on a training run, or on greedy, would be
    biased -- an episode that stopped at the first peptide over 0.75 never reveals
    what it would have reached at 0.9.
    """
    per_seed = []
    for path in sorted(REFS.glob("random_search_s*.csv")):
        with path.open() as fh:
            scores = np.array([float(r["score"]) for r in csv.DictReader(fh)])
        if scores.size:
            # One call per peptide, so successes per 1000 calls is just the rate.
            per_seed.append(
                {
                    "n": scores.size,
                    "mean_score": float(scores.mean()),
                    "success_rate": float((scores > threshold).mean()),
                    "successes_per_1k_calls": float((scores > threshold).mean() * 1000),
                    "calls_per_peptide": 1.0,
                }
            )
    if not per_seed:
        return None
    return {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}


def reference_value(refs: list[dict], method: str, threshold: float, field: str):
    """Mean over seeds of one reference-method field, or None if it wasn't run."""
    if method == "random_search":
        rescored = random_search_at(threshold)
        return rescored[field] if rescored and field in rescored else None
    vals = [
        float(r[field])
        for r in refs
        if r["method"] == method and float(r["threshold"]) == threshold
    ]
    return float(np.mean(vals)) if vals else None


def calls_to_success(run: dict, target: float) -> float:
    """Oracle calls until the batch success rate first reaches `target`; nan if never.

    This is the headline metric, not final success rate. The policy saturates deep
    inside the budget, so final numbers cannot separate the configurations -- how
    FAST a config got there is the thing the baseline and entropy knobs actually
    change.
    """
    hit = np.flatnonzero(run["success_rate"] >= target)
    return float(run["oracle_calls"][hit[0]]) if hit.size else float("nan")


# -- shared plumbing ---------------------------------------------------------


def rolling_mean(values: np.ndarray, frac: float) -> np.ndarray:
    """Centred rolling mean over `frac` of the series.

    A per-update rate is computed from one batch of 64 episodes, so over ~800
    updates the raw trace is a hairball that hides the trend it exists to show.
    Smoothing is applied to the DISPLAY only -- every number quoted in the tables
    comes from the unsmoothed CSV.
    """
    window = max(1, int(len(values) * frac))
    if window < 2:
        return values
    kernel = np.ones(window) / window
    # 'same' would taper the ends toward zero; padding with the edge values keeps
    # the first and last points honest.
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def seed_band(
    ax, runs: list[dict], field: str, colour: str, label: str, smooth: float = 0.0
):
    """Mean line over seeds with a min-max band.

    The band is min-max rather than +-sd deliberately: with three seeds an sd is
    barely an estimate, and min-max is the honest statement of "this is the whole
    spread we observed".
    """
    if not runs:
        return None
    grid = np.linspace(
        0, min(float(r["oracle_calls"][-1]) for r in runs), 400
    )
    curves = np.array(
        [np.interp(grid, r["oracle_calls"], r[field]) for r in runs]
    )
    if smooth > 0:
        curves = np.array([rolling_mean(c, smooth) for c in curves])
    ax.fill_between(
        grid, curves.min(axis=0), curves.max(axis=0), color=colour, alpha=0.16, lw=0
    )
    (line,) = ax.plot(grid, curves.mean(axis=0), color=colour, label=label)
    return line, grid, curves.mean(axis=0)


def place_direct_labels(ax, entries: list[tuple[float, float, str, str]], min_gap=0.058):
    """Name each series at the end of its line, pushing labels apart if they collide.

    Several palette slots sit below 3:1 on a light surface, so the relief rule
    applies: identity must never rest on colour alone. The legend plus these labels
    is what satisfies it -- which only works if the labels are actually legible, and
    converging curves (or a log axis) will stack them on top of each other.

    So positions are resolved in axes-fraction space: sort by height, then walk
    upward enforcing a minimum gap. The label may end up slightly off its line; the
    colour and the line's end position still identify it, and a readable label beats
    a precisely-placed unreadable one.
    """
    from matplotlib.transforms import blended_transform_factory

    if not entries:
        return
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "log":
        to_frac = lambda v: (np.log10(max(v, 1e-12)) - np.log10(lo)) / (
            np.log10(hi) - np.log10(lo)
        )
    else:
        to_frac = lambda v: (v - lo) / (hi - lo)

    placed = sorted(((to_frac(y), x, text, colour) for x, y, text, colour in entries))
    previous = -np.inf
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    for frac, x, text, colour in placed:
        frac = max(frac, previous + min_gap)
        previous = frac
        ax.annotate(
            text,
            xy=(x, frac),
            xycoords=transform,
            xytext=plotstyle.off(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=plotstyle.fs(9),
            color=colour,
            fontweight="bold",
        )


def runs_for(baseline: str, coef: float, threshold: float) -> list[dict]:
    out = [load_run(baseline, coef, s, threshold) for s in SEEDS]
    return [r for r in out if r is not None]


def finish(fig, name: str) -> None:
    # Oracle-call axes run to 256,000; six-digit ticks collide, especially in the
    # three-panel figures. Abbreviate to thousands and thin the ticks out.
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    for ax in fig.axes:
        if "oracle calls" in ax.get_xlabel():
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1000:g}k")
            )

    # Paper renders go to their own folder: the stems are the same, so writing
    # both targets side by side would leave a .png and a .pdf of the same name
    # with different text in them, and `\includegraphics{fig3}` picks whichever
    # the graphics driver prefers. A separate folder is also the thing to upload.
    out_dir = FIGS / "paper" if plotstyle.is_paper() else FIGS
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (pathlib.Path(name).stem + plotstyle.ext())
    fig.savefig(path)
    plotstyle.bind_caption(path.name)
    print(f"  wrote {path}")
    import matplotlib.pyplot as plt

    plt.close(fig)


# -- figures -----------------------------------------------------------------


def fig_learning_curves(threshold: float, coef: float) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    labels: list[tuple[float, float, str, str]] = []
    for baseline in BASELINE_ORDER:
        runs = runs_for(baseline, coef, threshold)
        got = seed_band(
            ax,
            runs,
            "mean_reward",
            BASELINE_COLOURS[baseline],
            BASELINE_LABELS[baseline],
            smooth=0.04,
        )
        if got:
            _, grid, mean = got
            labels.append((grid[-1], mean[-1], BASELINE_LABELS[baseline], BASELINE_COLOURS[baseline]))

    ax.axhline(0.0455, color=TEXT_SECONDARY, ls=":", lw=1.2)
    ax.annotate(
        "random 9-mer floor, 0.046",
        xy=(0, 0.0455),
        xytext=plotstyle.off(4, 6),
        textcoords="offset points",
        fontsize=plotstyle.fs(9),
        color=TEXT_SECONDARY,
    )
    ax.set_xlabel("cumulative oracle calls")
    ax.set_ylabel("mean terminal presentation score")
    plotstyle.axes_title(
        ax, f"Learning is not the hard part (entropy {coef:g}, threshold {threshold:g})"
    )
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right", ncol=1, bbox_to_anchor=(1.0, 0.09))
    ax.margins(x=0.16)
    place_direct_labels(ax, labels)
    # The companion sample-efficiency figure is numbered differently per threshold
    # (fig4 at 0.75, figS5 at 0.9), and it is only FLAT at 0.75. Both are read off
    # the data rather than written down, so this line cannot go stale.
    companion = figure_name("calls_to", threshold, 0.75).split("_")[0]
    cell_calls = []
    for b in plotstyle.BASELINE_ORDER:
        for c in ENTROPY_ORDER:
            vals = [calls_to_success(r, 0.75) for r in runs_for(b, c, threshold)]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                cell_calls.append(float(np.mean(vals)))
    if cell_calls and min(cell_calls) > 0:
        spread = max(cell_calls) / min(cell_calls)
        verdict = (
            f"which is flat ({spread:.1f}x between the fastest and slowest cell)"
            if spread < 1.4
            else f"where the spread is wider ({spread:.1f}x across cells)"
        )
    else:
        verdict = "for the per-cell numbers"
    plotstyle.note(
        ax, 0.0, -0.155,
        "All three modes reach a high score at a similar cost. What separates them "
        "is what happens AFTER: with no baseline the curve peaks and then decays, "
        "while both baselines hold.\nThe baseline buys stability, not speed -- "
        f"see {companion} for the sample-efficiency comparison, {verdict}.",
    )
    finish(fig, figure_name("learning_curves", threshold))


def fig_budget_honest(threshold: float, coef: float) -> None:
    """The figure that decides whether the project has a result."""
    import matplotlib.pyplot as plt

    refs = load_references()
    fig, ax = plt.subplots()
    labels: list[tuple[float, float, str, str]] = []
    for baseline in BASELINE_ORDER:
        runs = runs_for(baseline, coef, threshold)
        got = seed_band(
            ax,
            runs,
            "batch_successes_per_1k_calls",
            BASELINE_COLOURS[baseline],
            BASELINE_LABELS[baseline],
            smooth=0.08,
        )
        if got:
            _, grid, mean = got
            labels.append((grid[-1], mean[-1], BASELINE_LABELS[baseline], BASELINE_COLOURS[baseline]))

    # Reference methods are annotations, not series: grey, dashed, directly named.
    for method, pretty in (("random_search", "best-of-N random search"), ("greedy", "greedy hill-climb")):
        value = reference_value(refs, method, threshold, "successes_per_1k_calls")
        if value is None:
            continue
        ax.axhline(value, color=TEXT_SECONDARY, ls="--", lw=1.4)
        ax.annotate(
            f"{pretty}, {value:.1f}",
            xy=(0, value),
            xytext=plotstyle.off(4, 5),
            textcoords="offset points",
            fontsize=plotstyle.fs(9),
            color=TEXT_SECONDARY,
        )

    # Log y: the claim on this figure is a RATIO ("19x random search"), and on a
    # linear axis the two reference lines collapse onto the baseline and onto each
    # other. Log scale is what makes the multiples readable rather than decorative.
    ax.set_yscale("log")
    ax.set_xlabel("cumulative oracle calls")
    ax.set_ylabel("successes per 1000 oracle calls\n(rolling mean, log scale)")
    plotstyle.axes_title(
        ax, f"Does RL earn its place? Equal-budget comparison (threshold {threshold:g})"
    )
    # Read greedy's own numbers rather than hard-coding them: they differ between
    # thresholds, and a stale constant on a figure is exactly the kind of error
    # that survives into a write-up.
    greedy_success = reference_value(refs, "greedy", threshold, "success_rate")
    greedy_cost = reference_value(refs, "greedy", threshold, "calls_per_peptide")
    if greedy_success is not None and greedy_cost is not None:
        greedy_note = (
            f"Greedy's low position is a COST result, not a quality result: it "
            f"reaches a {greedy_success:.1%} success rate per peptide, but spends "
            f"~{greedy_cost:.0f} oracle calls on each one,\nbecause all 171 "
            f"neighbours must be scored before one can be chosen. "
        )
    else:
        greedy_note = ""
    plotstyle.note(
        ax, 0.0, -0.27,
        greedy_note
        + "Successes per 1000 calls is the metric that charges every method the "
        "same way.\nRandom MUTATION is not shown: it is provably stationary on the "
        "uniform distribution it starts from, so it measures the environment, not a "
        "method.",
    )
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.145))
    ax.margins(x=0.16)
    place_direct_labels(ax, labels)
    finish(fig, figure_name("budget_honest", threshold))


def fig_calls_to_success(threshold: float, target: float) -> None:
    """The ablation result: grouped bars, because the question is identity x identity."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    width = 0.26
    x = np.arange(len(ENTROPY_ORDER))
    for i, baseline in enumerate(BASELINE_ORDER):
        means, lo, hi = [], [], []
        for coef in ENTROPY_ORDER:
            vals = [calls_to_success(r, target) for r in runs_for(baseline, coef, threshold)]
            vals = [v for v in vals if np.isfinite(v)]
            mean = np.mean(vals) if vals else np.nan
            means.append(mean)
            # Min-max, matching the bands on every curve figure. An sd computed
            # from 3 seeds is barely an estimate, and an error bar invites being
            # read as a confidence interval, which 3 samples cannot support.
            lo.append(mean - np.min(vals) if vals else 0.0)
            hi.append(np.max(vals) - mean if vals else 0.0)
        errs = np.array([lo, hi])
        offset = (i - 1) * width
        # 2px surface gap between adjacent bars, per the mark spec.
        ax.bar(
            x + offset,
            means,
            width * 0.92,
            yerr=errs,
            capsize=3,
            color=BASELINE_COLOURS[baseline],
            label=BASELINE_LABELS[baseline],
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1.2},
        )
        for xi, m, e in zip(x + offset, means, errs[1]):
            if np.isfinite(m):
                ax.annotate(
                    f"{m/1000:.1f}k",
                    # Above the whisker, not the bar top, or the label lands on the
                    # error bar it is meant to be read alongside.
                    xy=(xi, m + (e if np.isfinite(e) else 0.0)),
                    xytext=plotstyle.off(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=plotstyle.fs(8),
                    color=TEXT_PRIMARY,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" for c in ENTROPY_ORDER])
    ax.set_xlabel("entropy coefficient")
    ax.set_ylabel(f"oracle calls to reach {target:.0%} success")
    plotstyle.axes_title(
        ax,
        f"Sample efficiency, not final score: calls to reach {target:.0%} "
        f"(threshold {threshold:g}; lower is better)",
    )
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    # Below the legend, not between the ticks and the axis label: at -0.085 this
    # line sat on top of both of them.
    plotstyle.note(
        ax, 0.0, -0.33,
        "bars show the full min-max range over 3 seeds, not a confidence interval",
        fontsize=plotstyle.fs(9), va="baseline",
    )
    finish(fig, figure_name("calls_to", threshold, target))


def _endpoint_mean(baseline: str, coef: float, threshold: float, field: str):
    """Across-seed mean of `field` at the end of the run, smoothed as plotted.

    Mirrors `seed_band`'s interpolate-then-smooth path exactly, so a number quoted
    in a caption is the number a reader sees at the end of the labelled curve.
    """
    series = []
    for r in runs_for(baseline, coef, threshold):
        if field.startswith("grad"):
            # grad_var is sampled every few updates; the rest of the column is nan.
            keep = np.isfinite(r["grad_var"]) & (r["grad_var"] > 0) & (r["grad_norm"] > 0)
        else:
            keep = np.isfinite(r[field])
        if keep.sum() > 1:
            series.append((r["oracle_calls"][keep], r[field][keep]))
    if not series:
        return None
    grid = np.linspace(0, min(float(c[-1]) for c, _ in series), 400)
    curves = np.array([rolling_mean(np.interp(grid, c, v), 0.08) for c, v in series])
    return float(curves.mean(axis=0)[-1])


GRAD_PANELS = [
    {
        "slug": "grad_variance_raw",
        "field": "grad_var",
        "ylabel": r"$\frac{1}{B}\sum_i \|g_i-\bar g\|^2$",
        "headline": "Raw gradient variance: scale-dependent",
    },
    {
        "slug": "grad_variance_scalefree",
        "field": "grad_var_normalised",
        "ylabel": r"$\frac{1}{B}\sum_i \|g_i-\bar g\|^2\ /\ (\frac{1}{B}\sum_i\|g_i\|)^2$",
        "headline": "Scale-free: noise per unit gradient size",
    },
]


def fig_grad_variance(threshold: float, coef: float) -> None:
    """Raw and scale-free gradient noise, as two figures that must be read together.

    tr(Sigma) grows with the SIZE of the gradients, and `none` never centres its
    advantage -- with terminal rewards in [0,1] its advantages are all positive and
    average ~0.9, so its gradients are an order of magnitude longer. Dividing by the
    mean per-episode norm squared is invariant to rescaling every gradient by any
    constant, so the scale-free figure asks the question the raw one cannot: is this
    estimator noisier, or merely bigger?

    These were one two-panel figure until they were split. Showing the raw one alone
    is the misreading the pair exists to prevent, so each note names the other by
    number and says so.
    """
    import matplotlib.pyplot as plt

    # Measured at the curve endpoints the figures label, never hard-coded: they
    # differ by nearly 10x between the two thresholds, and a stale constant printed
    # on a figure is exactly what survives into a write-up.
    raw_end = {b: _endpoint_mean(b, coef, threshold, "grad_var") for b in BASELINE_ORDER}
    norm_end = {b: _endpoint_mean(b, coef, threshold, "grad_norm") for b in BASELINE_ORDER}
    others = [b for b in BASELINE_ORDER if b != "none"]
    have = (
        raw_end.get("none")
        and norm_end.get("none")
        and all(raw_end.get(b) and norm_end.get(b) for b in others)
    )
    if have:
        raw_gap = float(np.mean([raw_end["none"] / raw_end[b] for b in others]))
        norm_gap = float(np.mean([norm_end["none"] / norm_end[b] for b in others]))
    else:
        raw_gap = norm_gap = None

    names = {
        panel["slug"]: figure_name(panel["slug"], threshold).rsplit(".", 1)[0].split("_")[0]
        for panel in GRAD_PANELS
    }
    raw_name, free_name = names["grad_variance_raw"], names["grad_variance_scalefree"]

    if raw_gap is not None:
        notes = {
            "grad_variance_raw": (
                f"With no baseline the gradient noise looks ~{raw_gap:.0f}x larger. "
                f"Read this with {free_name} or not at all: tr($\Sigma$) scales with "
                "the SIZE of the gradients,\nand this figure cannot tell a noisier "
                "estimator from a merely bigger one. On its own it overstates what "
                "the baseline does."
            ),
            "grad_variance_scalefree": (
                "Divide by the mean per-episode gradient norm squared -- invariant "
                "to rescaling every gradient by any constant -- and the ordering "
                f"REVERSES against {raw_name}.\nWith no baseline the advantage is "
                f"never centred, so its gradients are {norm_gap:.1f}x longer, and "
                f"{norm_gap:.1f}\u00b2 \u2248 {norm_gap ** 2:.0f} is more than enough "
                f"to account for the ~{raw_gap:.0f}x raw gap. The baseline shrinks "
                "gradients; it does not reduce relative noise."
            ),
        }
    else:
        notes = {
            "grad_variance_raw": (
                f"Scale-dependent: read with {free_name}, which divides out gradient "
                "size."
            ),
            "grad_variance_scalefree": (
                f"Noise per unit gradient size. The ordering reverses against "
                f"{raw_name}."
            ),
        }

    for panel in GRAD_PANELS:
        fig, ax = plt.subplots(figsize=plotstyle.size((7.8, 4.6), (5.5, 3.0)))
        labels: list[tuple[float, float, str, str]] = []
        for baseline in BASELINE_ORDER:
            # grad_var is only measured every grad_var_every updates; rest are nan.
            trimmed = []
            for r in runs_for(baseline, coef, threshold):
                keep = (
                    np.isfinite(r["grad_var"])
                    & (r["grad_var"] > 0)
                    & (r["grad_norm"] > 0)
                )
                if keep.sum() > 1:
                    trimmed.append(
                        {
                            "oracle_calls": r["oracle_calls"][keep],
                            "grad_var": r["grad_var"][keep],
                            "grad_var_normalised": r["grad_var"][keep]
                            / r["grad_norm"][keep] ** 2,
                        }
                    )
            got = seed_band(
                ax,
                trimmed,
                panel["field"],
                BASELINE_COLOURS[baseline],
                BASELINE_LABELS[baseline],
                smooth=0.08,
            )
            if got:
                _, grid, mean = got
                labels.append(
                    (grid[-1], mean[-1], BASELINE_LABELS[baseline], BASELINE_COLOURS[baseline])
                )
        ax.set_yscale("log")
        ax.set_xlabel("cumulative oracle calls")
        ax.set_ylabel(panel["ylabel"])
        ax.margins(x=0.22)
        place_direct_labels(ax, labels)
        ax.legend(loc="best")
        plotstyle.axes_title(
            ax,
            f"{panel['headline']} (entropy {coef:g}, threshold {threshold:g})",
        )
        plotstyle.note(fig, 0.045, -0.015, notes[panel["slug"]])
        fig.tight_layout(rect=plotstyle.rect((0, 0.06, 1, 0.93)))
        finish(fig, figure_name(panel["slug"], threshold))


def fig_diversity(threshold: float) -> None:
    """Small multiples: one panel per baseline, one line per entropy coefficient.

    Entropy is an ordered quantity, so it takes one hue at three lightnesses rather
    than three categorical hues.

    IMPORTANT: this plots the POOLED batch metric, over 64 episodes that each began
    at a different random 9-mer. Independent random 9-mers are already 8.55 Hamming
    apart, so this number cannot detect mode collapse -- a policy that walks each
    start deterministically to its own endpoint still scores ~5.5 here. The figure
    therefore carries that caveat on its face, because it is read on its own. The
    measurement that isolates the policy is fig8_fixed_start_diversity.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 3, figsize=plotstyle.size((11.0, 4.0), (5.5, 2.6)), sharey=True
    )
    for ax, baseline in zip(axes, BASELINE_ORDER):
        for coef in ENTROPY_ORDER:
            seed_band(
                ax,
                runs_for(baseline, coef, threshold),
                "mean_pairwise_hamming",
                ENTROPY_COLOURS[coef],
                f"entropy {coef:g}",
                smooth=0.04,
            )
        ax.axhline(8.55, color=TEXT_SECONDARY, ls=":", lw=1.2)
        plotstyle.panel_title(ax, BASELINE_LABELS[baseline], fontsize=11)
        ax.set_xlabel("oracle calls")
    axes[0].set_ylabel("mean pairwise Hamming distance")
    axes[0].annotate(
        "random 9-mers, 8.55",
        xy=(0, 8.55),
        xytext=plotstyle.off(4, -12),
        textcoords="offset points",
        fontsize=plotstyle.fs(9),
        color=TEXT_SECONDARY,
    )
    axes[0].set_ylim(0, 9.4)
    axes[-1].legend(loc="lower left", fontsize=plotstyle.fs(9))
    plotstyle.figure_title(
        fig,
        f"Batch diversity, pooled over 64 independent start states "
        f"(threshold {threshold:g})",
    )
    # The entropy-0 endpoint differs by baseline and by threshold, so the range is
    # measured rather than written down.
    zero_ends = [
        v for v in (
            _endpoint_mean(b, 0.0, threshold, "mean_pairwise_hamming")
            for b in BASELINE_ORDER
        ) if v is not None
    ]
    zero_lo, zero_hi = (min(zero_ends), max(zero_ends)) if zero_ends else (0.0, 0.0)
    plotstyle.note(
        fig,
        0.045,
        -0.015,
        "This is NOT a mode-collapse test. Every episode in a batch starts from a "
        "different random 9-mer, and independent random 9-mers are already 8.55 "
        "Hamming apart,\nso most of what is plotted here is the spread of the START "
        "STATES. At entropy 0 the converged policy maps each start state to "
        f"essentially one endpoint and still scores {zero_lo:.1f}-{zero_hi:.1f} on "
        "this axis.\nFor the policy\u2019s own "
        "spread, see fig8_fixed_start_diversity.",
    )
    fig.tight_layout(rect=plotstyle.rect((0, 0.06, 1, 0.93)))
    finish(fig, figure_name("pooled_diversity", threshold))


def fig_anchor_motif(threshold: float, coef: float) -> None:
    """Did the policy find the real A*02:01 anchors, or a predictor artifact?"""
    import matplotlib.pyplot as plt

    peptides: list[str] = []
    for baseline in BASELINE_ORDER:
        for seed in SEEDS:
            peptides += [
                p for p, s in load_peptides(baseline, coef, seed, threshold) if s > threshold
            ]
    if not peptides:
        print("  (no successful peptides found; skipping motif figure)")
        return

    fig, axes = plt.subplots(
        1, 2, figsize=plotstyle.size((11.0, 4.0), (5.5, 2.5)), sharey=True
    )
    for ax, position in zip(axes, (2, 9)):
        counts = np.array(
            [sum(1 for p in peptides if p[position - 1] == aa) for aa in AMINO_ACIDS],
            dtype=float,
        )
        freq = counts / counts.sum()
        order = np.argsort(-freq)
        letters = [AMINO_ACIDS[i] for i in order]
        # Expected colour is the entity's, so highlight is by the known motif, which
        # is a status-like fact about the residue, not a rank.
        colours = [
            BASELINE_COLOURS["none"] if letters[i] in ANCHOR_MOTIF[position] else "#c9d7e6"
            for i in range(len(letters))
        ]
        ax.bar(range(len(letters)), freq[order] * 100, color=colours, width=0.76)
        ax.axhline(5.0, color=TEXT_SECONDARY, ls=":", lw=1.2)
        ax.set_xticks(range(len(letters)))
        ax.set_xticklabels(letters, fontsize=plotstyle.fs(9))
        plotstyle.panel_title(
            ax,
            f"P{position} - canonical anchor: {', '.join(ANCHOR_MOTIF[position])}",
            fontsize=11,
        )
        ax.set_xlabel("amino acid")
    axes[0].set_ylabel("frequency in successful peptides (%)")
    # Anchored at the right, where the bars have decayed to nothing, so the label
    # never sits on top of the tallest bar it is meant to be read against.
    axes[0].annotate(
        "uniform, 5%",
        xy=(len(AMINO_ACIDS) - 1, 5.0),
        xytext=plotstyle.off(-4, 5),
        textcoords="offset points",
        ha="right",
        fontsize=plotstyle.fs(9),
        color=TEXT_SECONDARY,
    )
    plotstyle.figure_title(
        fig,
        f"Recovered motif vs known HLA-A*02:01 anchors  (n={len(peptides)} peptides)",
        x=0.07,
    )
    plotstyle.note(
        fig, 0.045, -0.015,
        "Nothing in the reward told the policy that P2 and P9 were special; it "
        "inferred that from the oracle alone. But the oracle is MHCflurry, so this "
        "shows the policy\nrecovered the motif MHCflurry encodes -- which is "
        "consistent with the published biology, and is NOT a binding measurement. "
        "The held-out predictor agrees (figS9).",
    )
    fig.tight_layout(rect=plotstyle.rect((0, 0.05, 1, 0.93)))
    finish(fig, figure_name("anchor_motif", threshold))


# -- tables ------------------------------------------------------------------

TABLE_FIELDS = [
    "threshold",
    "baseline",
    "entropy_coef",
    "n_seeds",
    "calls_to_50pct_mean",
    "calls_to_50pct_sd",
    "calls_to_75pct_mean",
    "calls_to_75pct_sd",
    "final_success_mean",
    "final_success_sd",
    "final_mean_reward_mean",
    "final_entropy_mean",
    "final_hamming_mean",
    "grad_var_median",
    "grad_var_normalised_median",
    "grad_norm_median",
    "batch_succ_per_1k_final_mean",
    "cum_succ_per_1k_final_mean",
    "total_oracle_calls_mean",
]


def summary_rows(thresholds: list[float]) -> list[dict]:
    rows = []
    for threshold in thresholds:
        for baseline in BASELINE_ORDER:
            for coef in ENTROPY_ORDER:
                runs = runs_for(baseline, coef, threshold)
                if not runs:
                    continue

                def tail(field, runs=runs):
                    # Mean of the last 5 updates: one batch of 64 is a noisy estimate
                    # of a rate, and the deck should not quote a single batch.
                    return np.array([float(np.mean(r[field][-5:])) for r in runs])

                c50 = np.array([calls_to_success(r, 0.50) for r in runs])
                c75 = np.array([calls_to_success(r, 0.75) for r in runs])
                gv, gvn, gn = [], [], []
                for r in runs:
                    keep = (
                        np.isfinite(r["grad_var"])
                        & (r["grad_var"] > 0)
                        & (r["grad_norm"] > 0)
                    )
                    if not keep.any():
                        continue
                    gv.append(float(np.median(r["grad_var"][keep])))
                    gn.append(float(np.median(r["grad_norm"][keep])))
                    gvn.append(
                        float(np.median(r["grad_var"][keep] / r["grad_norm"][keep] ** 2))
                    )
                gv, gvn, gn = np.array(gv), np.array(gvn), np.array(gn)

                def ms(values):
                    values = values[np.isfinite(values)]
                    if values.size == 0:
                        return float("nan"), float("nan")
                    return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0

                c50m, c50s = ms(c50)
                c75m, c75s = ms(c75)
                sm, ss = ms(tail("success_rate"))
                rows.append(
                    {
                        "threshold": threshold,
                        "baseline": baseline,
                        "entropy_coef": coef,
                        "n_seeds": len(runs),
                        "calls_to_50pct_mean": c50m,
                        "calls_to_50pct_sd": c50s,
                        "calls_to_75pct_mean": c75m,
                        "calls_to_75pct_sd": c75s,
                        "final_success_mean": sm,
                        "final_success_sd": ss,
                        "final_mean_reward_mean": ms(tail("mean_reward"))[0],
                        "final_entropy_mean": ms(tail("entropy"))[0],
                        "final_hamming_mean": ms(tail("mean_pairwise_hamming"))[0],
                        "grad_var_median": float(np.median(gv)) if gv.size else float("nan"),
                        "grad_var_normalised_median": (
                            float(np.median(gvn)) if gvn.size else float("nan")
                        ),
                        "grad_norm_median": float(np.median(gn)) if gn.size else float("nan"),
                        "batch_succ_per_1k_final_mean": ms(tail("batch_successes_per_1k_calls"))[0],
                        "cum_succ_per_1k_final_mean": ms(tail("successes_per_1k_calls"))[0],
                        "total_oracle_calls_mean": float(
                            np.mean([r["oracle_calls"][-1] for r in runs])
                        ),
                    }
                )
    return rows


def print_markdown(rows: list[dict], refs: list[dict]) -> None:
    def fmt(value, nan="--", spec="{:.0f}"):
        return nan if not np.isfinite(value) else spec.format(value)

    for threshold in sorted({r["threshold"] for r in rows}):
        subset = [r for r in rows if r["threshold"] == threshold]
        print(f"\n### Grid, threshold {threshold:g}\n")
        print("| baseline | entropy | calls to 50% | calls to 75% | final success | grad var raw | grad var scale-free | succ/1k (batch) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in subset:
            print(
                f"| {BASELINE_LABELS[r['baseline']]} | {r['entropy_coef']:g} "
                f"| {fmt(r['calls_to_50pct_mean'])} ± {fmt(r['calls_to_50pct_sd'])} "
                f"| {fmt(r['calls_to_75pct_mean'])} ± {fmt(r['calls_to_75pct_sd'])} "
                f"| {fmt(r['final_success_mean'], spec='{:.3f}')} ± {fmt(r['final_success_sd'], spec='{:.3f}')} "
                f"| {fmt(r['grad_var_median'], spec='{:.3g}')} "
                f"| {fmt(r['grad_var_normalised_median'], spec='{:.2f}')} "
                f"| {fmt(r['batch_succ_per_1k_final_mean'], spec='{:.0f}')} |"
            )

    if refs:
        print("\n### Reference methods, equal budget\n")
        print("| method | threshold | peptides | calls/peptide | mean score | success | succ/1k | Hamming |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        grouped = defaultdict(list)
        for r in refs:
            if r["method"] == "random_search":
                continue  # handled below, re-scored at every threshold
            grouped[(r["method"], float(r["threshold"]))].append(r)
        for (method, threshold), group in sorted(grouped.items()):
            def avg(field):
                return float(np.mean([float(g[field]) for g in group]))

            print(
                f"| {method} | {threshold:g} | {avg('n'):.0f} | {avg('calls_per_peptide'):.1f} "
                f"| {avg('mean_score'):.4f} | {avg('success_rate'):.3f} "
                f"| {avg('successes_per_1k_calls'):.1f} | {avg('mean_pairwise_hamming'):.2f} |"
            )
        hamming = float(
            np.mean([float(r["mean_pairwise_hamming"]) for r in refs if r["method"] == "random_search"])
        )
        for threshold in sorted({float(r["threshold"]) for r in refs}):
            rescored = random_search_at(threshold)
            if rescored is None:
                continue
            print(
                f"| random_search | {threshold:g} | {rescored['n']:.0f} | 1.0 "
                f"| {rescored['mean_score']:.4f} | {rescored['success_rate']:.3f} "
                f"| {rescored['successes_per_1k_calls']:.1f} | {hamming:.2f} |"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.75, 0.9])
    parser.add_argument("--coef", type=float, default=DEFAULT_COEF)
    parser.add_argument(
        "--results-dir",
        default=None,
        help="root holding runs/, references/ and figures/ (default: ./results)",
    )
    plotstyle.add_style_args(parser)
    args = parser.parse_args()

    if args.results_dir is not None:
        global RUNS, REFS, FIGS
        root = pathlib.Path(args.results_dir)
        RUNS, REFS, FIGS = root / "runs", root / "references", root / "figures"

    apply_style(args.style, args.paper_width)
    available = []
    for threshold in args.thresholds:
        if any(runs_for(b, c, threshold) for b in BASELINE_ORDER for c in ENTROPY_ORDER):
            available.append(threshold)
        else:
            print(f"no runs found for threshold {threshold:g}; skipping")
    if not available:
        print("no run CSVs in results/runs -- nothing to plot")
        return 1

    for threshold in available:
        print(f"\nthreshold {threshold:g}:")
        fig_learning_curves(threshold, args.coef)
        fig_budget_honest(threshold, args.coef)
        fig_calls_to_success(threshold, 0.50)
        fig_calls_to_success(threshold, 0.75)
        fig_grad_variance(threshold, args.coef)
        fig_diversity(threshold)
        fig_anchor_motif(threshold, args.coef)

    if plotstyle.is_paper():
        plotstyle.write_captions(FIGS / "paper" / "captions.tex")

    rows = summary_rows(available)
    out = FIGS.parent / "summary_table.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")
    print_markdown(rows, load_references())
    return 0


if __name__ == "__main__":
    sys.exit(main())
