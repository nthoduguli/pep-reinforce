"""Held-out-oracle check: do the policy's peptides survive a predictor it never saw?

Two subcommands.

    python scripts/second_oracle.py export
    python scripts/second_oracle.py compare --scores <file> --label netmhcpan-4.1

`export` writes a single peptide list for the NetMHCpan-4.1 web server. SPEC.md
specifies that scoring step is done by hand by the user: NetMHCpan is licence-gated
and is not installed on this cluster, and scripting submissions to a public academic
web service is not something this repo does. So the automation stops at the file,
and picks up again at `compare`.

`compare` is deliberately format-tolerant -- it reads NetMHCpan's raw text output,
or any CSV/TSV with a peptide column and a score column -- so the same code path
serves the manual NetMHCpan route and any predictor that can be run locally.

WHY THIS CHECK EXISTS. Everything in RESULTS.md is MHCflurry's opinion. A policy
trained against one predictor can learn that predictor's quirks instead of the
biology, and the reward would look identical either way. The only way to tell those
apart is to score the same peptides with something that was not in the loop.

WHAT IT CANNOT SETTLE. SPEC.md's own warning: MHCflurry and NetMHCpan are trained
largely on overlapping mass-spec data. Agreement is therefore weak evidence -- it
rules out the most parochial kind of overfitting, not shared bias in the field's
training data. Disagreement would be the informative outcome.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import AMINO_ACIDS, plotstyle
from pep_reinforce.oracle import MHCflurryOracle

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
REFS = ROOT / "results" / "references"
OUT = ROOT / "results" / "second_oracle"

SEEDS = [0, 1, 2]

# Chosen from results/summary_table.csv by final success rate at threshold 0.75.
# The contrast is the point: both configs produce peptides MHCflurry scores highly,
# so if the second predictor separates them the way MHCflurry does, that ordering is
# not an artifact of the training oracle.
BEST = ("value", 0.0)
WORST = ("none", 0.05)

N_POLICY = 300
N_REFERENCE = 200


def tail_peptides(baseline: str, coef: float, threshold: float, n: int, rng) -> list[str]:
    """Peptides from the converged policy: the last batch of each seed's run."""
    pool: list[str] = []
    for seed in SEEDS:
        path = RUNS / f"{baseline}_e{coef:g}_s{seed}.csv".replace(".csv", "_peptides.csv")
        if threshold != 0.75:
            path = RUNS / f"{baseline}_e{coef:g}_s{seed}_t{threshold:g}_peptides.csv"
        if not path.exists():
            continue
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        # Only the final batch, so these are the CONVERGED policy's output rather
        # than a mixture of every stage of training.
        last = max(int(r["oracle_calls"]) for r in rows)
        pool += [r["peptide"] for r in rows if int(r["oracle_calls"]) == last]
    if not pool:
        return []
    take = min(n, len(pool))
    return list(rng.choice(np.array(pool), size=take, replace=False))


def greedy_peptides(n: int, rng) -> list[str]:
    pool: list[str] = []
    for path in sorted(REFS.glob("greedy_s*_t0.75.csv")):
        with path.open() as fh:
            pool += [r["peptide"] for r in csv.DictReader(fh)]
    if not pool:
        return []
    return list(rng.choice(np.array(pool), size=min(n, len(pool)), replace=False))


def random_peptides(n: int, rng) -> list[str]:
    idx = rng.integers(0, 20, size=(n, 9))
    return ["".join(AMINO_ACIDS[j] for j in row) for row in idx]


def cmd_export(args) -> int:
    rng = np.random.default_rng(args.seed)
    groups = {
        "best_policy": tail_peptides(*BEST, args.threshold, N_POLICY, rng),
        "worst_policy": tail_peptides(*WORST, args.threshold, N_POLICY, rng),
        "greedy": greedy_peptides(N_REFERENCE, rng),
        # The negative control, and the most important group in the file. Without it
        # there is no way to tell "the second predictor likes these peptides" from
        # "the second predictor likes everything".
        "random_control": random_peptides(N_REFERENCE, rng),
    }

    membership: dict[str, list[str]] = {}
    for name, peptides in groups.items():
        print(f"  {name:16s} {len(peptides):>4} peptides")
        for peptide in peptides:
            membership.setdefault(peptide, [])
            if name not in membership[peptide]:
                membership[peptide].append(name)

    ordered = sorted(membership)
    print(f"\n  {len(ordered)} unique peptides "
          f"({sum(len(g) for g in groups.values()) - len(ordered)} shared across groups)")

    oracle = MHCflurryOracle()
    scores = oracle.score(ordered)

    OUT.mkdir(parents=True, exist_ok=True)
    peptide_file = OUT / "peptides_for_netmhcpan.txt"
    peptide_file.write_text("\n".join(ordered) + "\n")

    manifest = OUT / "manifest.csv"
    with manifest.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["peptide", "groups", "mhcflurry_score"])
        for peptide, score in zip(ordered, scores):
            writer.writerow([peptide, "|".join(membership[peptide]), f"{float(score):.6f}"])

    print(f"\nwrote {peptide_file.relative_to(ROOT)}")
    print(f"wrote {manifest.relative_to(ROOT)}")
    print(
        "\nNext, by hand:\n"
        "  1. Open https://services.healthtech.dtu.dk/services/NetMHCpan-4.1/\n"
        "  2. Paste the contents of the peptide file, set peptide length 9,\n"
        "     allele HLA-A*02:01, input type 'Peptide'.\n"
        "  3. Save the result page as text, then:\n"
        "       python scripts/second_oracle.py compare --scores <that file>"
    )
    return 0


# -- parsing -----------------------------------------------------------------

PEPTIDE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{8,12}$")


def parse_scores(path: pathlib.Path) -> tuple[dict[str, float], str, bool]:
    """Return {peptide: value}, the column name used, and whether lower is better.

    Handles NetMHCpan's whitespace-aligned text output and ordinary CSV/TSV. For
    NetMHCpan the eluted-ligand percentile rank (%Rank_EL) is preferred, because a
    percentile is allele-calibrated and therefore comparable across predictors in a
    way a raw score is not. Lower %Rank means a stronger predicted binder, so the
    direction flag travels with the value.
    """
    text = path.read_text(errors="replace")
    lines = text.splitlines()

    # Every line that *might* be the header, not just the first. NetMHCpan prints
    # its own banner above the table --
    #     # Rank Threshold for Strong binding peptides   0.500
    # -- which contains both "peptide" and "rank", so stopping at the first loose
    # match lands on a banner line whose columns cannot be resolved; the parse then
    # falls through to the CSV branch and dies on a whitespace-aligned file. Keep
    # scanning until a candidate actually yields both a peptide and a score column.
    candidates = [
        i
        for i, line in enumerate(lines)
        if "peptide" in line.lower()
        and ("rank" in line.lower() or "score" in line.lower())
        and "," not in line
        and "\t" not in line
    ]

    for header_idx in candidates:
        header = lines[header_idx].split()
        lower_header = [h.lower() for h in header]

        def find(*names, _header=lower_header):
            for name in names:
                for j, h in enumerate(_header):
                    if h == name or h.lstrip("%") == name.lstrip("%"):
                        return j
            return None

        pep_col = find("peptide")
        rank_col = find("%rank_el", "rank_el", "%rank")
        score_col = find("score_el", "score", "el_score")
        use_rank = rank_col is not None
        col = rank_col if use_rank else score_col
        if pep_col is None or col is None:
            continue
        values: dict[str, float] = {}
        for line in lines[header_idx + 1 :]:
            parts = line.split()
            if len(parts) <= max(pep_col, col):
                continue
            peptide = parts[pep_col]
            if not PEPTIDE_RE.match(peptide):
                continue
            try:
                values[peptide] = float(parts[col])
            except ValueError:
                continue
        if values:
            return values, header[col], use_rank

    # Fall back to delimited text.
    delimiter = "\t" if "\t" in text.splitlines()[0] else ","
    with path.open() as fh:
        rows = list(csv.DictReader(fh, delimiter=delimiter))
    if not rows:
        raise SystemExit(f"could not find peptide/score columns in {path}")
    fields = {k.lower(): k for k in rows[0]}
    pep_key = next((fields[k] for k in fields if "peptide" in k), None)
    rank_key = next((fields[k] for k in fields if "rank" in k), None)
    score_key = next(
        (fields[k] for k in fields if "score" in k or "pred" in k or "ic50" in k), None
    )
    if pep_key is None or (rank_key is None and score_key is None):
        raise SystemExit(f"could not find peptide/score columns in {path}")
    use_rank = rank_key is not None
    key = rank_key if use_rank else score_key
    values = {}
    for row in rows:
        try:
            values[row[pep_key].strip()] = float(row[key])
        except (TypeError, ValueError):
            continue
    return values, key, use_rank


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without pulling in scipy."""

    def rank(values):
        order = values.argsort()
        ranks = np.empty(len(values), dtype=float)
        ranks[order] = np.arange(len(values), dtype=float)
        # Average ranks within ties, or ties bias the coefficient.
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inverse, ranks)
        return (sums / counts)[inverse]

    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denominator) if denominator else float("nan")


def cmd_compare(args) -> int:
    manifest_path = OUT / "manifest.csv"
    if not manifest_path.exists():
        raise SystemExit("run `second_oracle.py export` first")
    with manifest_path.open() as fh:
        manifest = list(csv.DictReader(fh))

    values, column, lower_is_better = parse_scores(pathlib.Path(args.scores))
    print(f"parsed {len(values)} scores from {args.scores} (column {column!r}, "
          f"{'lower' if lower_is_better else 'higher'} is better)")

    matched = [r for r in manifest if r["peptide"] in values]
    missing = len(manifest) - len(matched)
    print(f"matched {len(matched)}/{len(manifest)} manifest peptides"
          + (f" ({missing} missing)" if missing else ""))
    if not matched:
        raise SystemExit("no peptides matched the manifest")

    for row in matched:
        row["second"] = values[row["peptide"]]
        row["mhcflurry"] = float(row["mhcflurry_score"])

    second = np.array([r["second"] for r in matched])
    flurry = np.array([r["mhcflurry"] for r in matched])
    # MHCflurry high = good; a percentile rank is low = good. Flip so a positive
    # correlation always means "the two predictors agree".
    rho = spearman(flurry, -second if lower_is_better else second)
    print(f"\nSpearman(MHCflurry, {args.label}) = {rho:+.3f}  (positive = agreement)")

    groups = sorted({g for r in matched for g in r["groups"].split("|")})
    print(f"\n| group | n | MHCflurry mean | {args.label} median | strong binders |")
    print("| --- | --- | --- | --- | --- |")
    summary = []
    for group in groups:
        subset = [r for r in matched if group in r["groups"].split("|")]
        vals = np.array([r["second"] for r in subset])
        mf = np.array([r["mhcflurry"] for r in subset])
        # NetMHCpan's own convention for a strong binder is %Rank_EL < 0.5.
        strong = float((vals < args.strong).mean()) if lower_is_better else float(
            (vals > args.strong).mean()
        )
        summary.append((group, len(subset), mf.mean(), float(np.median(vals)), strong))
        print(f"| {group} | {len(subset)} | {mf.mean():.4f} | {np.median(vals):.4g} | {strong:.1%} |")

    out = OUT / f"comparison_{args.label.replace('/', '_')}.csv"
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group", "n", "mhcflurry_mean", f"{args.label}_median", "frac_strong"])
        writer.writerows(summary)
    print(f"\nwrote {out.relative_to(ROOT)}")

    make_figure(
        matched, args.label, column, lower_is_better, args.strong,
        style=getattr(args, "style", "slide"),
        paper_width=getattr(args, "paper_width", plotstyle.PAPER_WIDTH_IN),
    )
    return 0


DISPLAY_NAMES = {
    "netmhcpan-4.1": "NetMHCpan-4.1",
    "netmhcpan-4.0": "NetMHCpan-4.0",
    "netmhciipan-4.3": "NetMHCIIpan-4.3",
    "mhcflurry": "MHCflurry",
}


def make_figure(matched, label, column, lower_is_better, strong_cut,
                style: str = "slide",
                paper_width: float = plotstyle.PAPER_WIDTH_IN) -> None:
    from pep_reinforce.plotstyle import BASELINE_COLOURS, TEXT_SECONDARY, apply_style

    apply_style(style, paper_width)
    import matplotlib.pyplot as plt

    # `label` doubles as the filename stem, so it arrives lower-case. Prose gets the
    # predictor's published capitalisation; the stem below keeps `label` untouched.
    display = DISPLAY_NAMES.get(label.lower(), label)

    groups = ["random_control", "greedy", "worst_policy", "best_policy"]
    groups = [g for g in groups if any(g in r["groups"].split("|") for r in matched)]
    # One hue per panel rather than four hues on one scatter: four categorical slots
    # do not clear the all-pairs colour-separation floors, and faceting sidesteps the
    # cap entirely while making each group's cloud easier to read.
    fig, axes = plt.subplots(
        1, len(groups),
        figsize=plotstyle.size((3.4 * len(groups), 4.0), (5.5, 1.9)),
        sharex=True, sharey=True,
    )
    axes = np.atleast_1d(axes)
    colour = BASELINE_COLOURS["none"]
    for ax, group in zip(axes, groups):
        subset = [r for r in matched if group in r["groups"].split("|")]
        x = np.array([r["second"] for r in subset])
        y = np.array([r["mhcflurry"] for r in subset])
        ax.scatter(x, y, s=14, color=colour, alpha=0.45, linewidths=0)
        ax.axvline(strong_cut, color=TEXT_SECONDARY, ls="--", lw=1.2)
        plotstyle.panel_title(ax, f"{group}  (n={len(subset)})", fontsize=11)
        ax.set_xlabel(f"{display}\n{column}")
        if lower_is_better:
            ax.set_xscale("log")
    axes[0].set_ylabel("MHCflurry presentation score")
    axes[0].annotate(
        f"strong binder\ncut-off {strong_cut:g}",
        xy=(strong_cut, 0.5),
        xytext=plotstyle.off(6, 0),
        textcoords="offset points",
        fontsize=plotstyle.fs(9),
        color=TEXT_SECONDARY,
    )
    plotstyle.figure_title(
        fig,
        f"Held-out oracle: does {display} agree with MHCflurry?",
        x=0.06,
    )
    plotstyle.note(
        fig, 0.06, -0.02,
        f"Each point is one peptide, scored by both predictors. {display} was never "
        f"in the training loop, so agreement here is evidence the policy learned "
        f"something\nbeyond MHCflurry's quirks -- but the two predictors share much "
        f"of their training data, so this rules out parochial overfitting, not "
        f"shared bias in the field.\nIt is a predictor-vs-predictor check and NOT "
        f"a binding measurement. Dashed line: {display}'s own strong-binder "
        f"cut-off at {column} < {strong_cut:g}.",
    )
    fig.tight_layout(rect=plotstyle.rect((0, 0, 1, 0.92)))

    figs = ROOT / "results" / "figures"
    out_dir = figs / "paper" if plotstyle.is_paper() else figs
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"figS9_second_oracle_{label.replace('/', '_')}"
    path = out_dir / (stem + plotstyle.ext())
    fig.savefig(path)
    print(f"wrote {path.relative_to(ROOT)}")
    plotstyle.bind_caption(path.name)
    if plotstyle.is_paper():
        plotstyle.write_captions(out_dir / "captions_figS9.tex")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export", help="write the peptide list and manifest")
    p_export.add_argument("--threshold", type=float, default=0.75)
    p_export.add_argument("--seed", type=int, default=0)
    p_export.set_defaults(func=cmd_export)

    p_compare = sub.add_parser("compare", help="join second-oracle scores to the manifest")
    p_compare.add_argument("--scores", required=True)
    p_compare.add_argument("--label", default="netmhcpan-4.1")
    p_compare.add_argument(
        "--strong",
        type=float,
        default=0.5,
        help="strong-binder cut-off on the second oracle's scale (default %%Rank_EL < 0.5)",
    )
    plotstyle.add_style_args(p_compare)
    p_compare.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
