"""The two budget-matched reference methods: best-of-N random search and greedy
hill-climbing. One (method, seed, threshold) per invocation so Slurm can fan out.

    source env.sh
    python scripts/run_references.py --method random_search --seed 0
    python scripts/run_references.py --method greedy --seed 0 --threshold 0.9

These are the methods that decide whether the project has a result. REINFORCE
beating `random_mutation` proves nothing -- that reference is provably stationary on
the uniform distribution it starts from, so it measures the environment, not the
method. Search at an equal number of oracle calls is the real competitor.

Writes results/references/<method>_s<seed>[_t<threshold>].csv, one row per scored
peptide, plus a one-line summary to results/references/summary.csv.

Per-peptide scores are written, not just aggregates, so the success threshold can be
re-applied afterwards. That is legitimate HERE and not for the training runs:
random_search never halts early, so its sample is unbiased at every threshold. Greedy
does halt early, so its file is valid only at the threshold it ran under -- hence
`--threshold` is part of its filename.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce.baselines import greedy_hill_climb, random_search
from pep_reinforce.env import MutationEnv
from pep_reinforce.oracle import MHCflurryOracle

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "references"

SUMMARY_FIELDS = [
    "method",
    "seed",
    "threshold",
    "budget",
    "n",
    "mean_score",
    "median_score",
    "max_score",
    "success_rate",
    "unique_fraction",
    "mean_pairwise_hamming",
    "oracle_calls",
    "calls_per_peptide",
    "successes_per_1k_calls",
    "wall_minutes",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["random_search", "greedy"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--budget", type=int, default=256_000)
    parser.add_argument("--n-steps", type=int, default=5)
    parser.add_argument("--out-dir", default=str(RESULTS))
    args = parser.parse_args()

    # random_search never early-stops, so its sample is threshold-independent and
    # running it once per threshold would just burn budget on identical work.
    early_stop = args.threshold if args.method == "greedy" else None

    oracle = MHCflurryOracle()
    # No hard budget on the oracle: these functions take the budget as an argument
    # and stop themselves, and a backstop here would abort mid-neighbourhood.
    env = MutationEnv(
        oracle=oracle,
        n_steps=args.n_steps,
        success_threshold=args.threshold,
        early_stop_threshold=early_stop,
    )
    rng = np.random.default_rng(args.seed)

    stem = f"{args.method}_s{args.seed}"
    if args.method == "greedy":
        stem = f"{stem}_t{args.threshold:g}"

    print(
        f"=== {stem} === budget {args.budget} threshold {args.threshold:g} "
        f"early_stop {early_stop}",
        flush=True,
    )
    started = time.time()
    if args.method == "random_search":
        result = random_search(env, args.budget, rng)
    else:
        result = greedy_hill_climb(env, args.budget, rng)
    wall = (time.time() - started) / 60

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / f"{stem}.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["peptide", "score"])
        for peptide, score in zip(result.peptides, result.scores):
            writer.writerow([peptide, f"{float(score):.6f}"])

    row = {
        "method": args.method,
        "seed": args.seed,
        "threshold": args.threshold,
        "budget": args.budget,
        "wall_minutes": round(wall, 2),
        **result.summary(args.threshold),
    }
    summary = out_dir / "summary.csv"
    # Append, so 9 parallel Slurm tasks each add their own line. Each task writes a
    # single short line, which is atomic enough in practice on this filesystem; the
    # per-task CSVs above are the authoritative record if a line is ever lost.
    write_header = not summary.exists()
    with summary.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in SUMMARY_FIELDS})

    print(
        f"done in {wall:.1f} min: {row['n']} peptides, {row['oracle_calls']} calls, "
        f"{row['calls_per_peptide']:.1f} calls/peptide, "
        f"mean {row['mean_score']:.4f}, succ {row['success_rate']:.4f}, "
        f"{row['successes_per_1k_calls']:.2f} succ/1k, "
        f"hamming {row['mean_pairwise_hamming']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
