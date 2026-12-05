"""Build step 2 check: what do the feedback-free reference methods give us?

    source env.sh && python scripts/run_baselines.py

Writes results/baselines.csv. Greedy hill-climbing is build step 5 and is not here.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce.baselines import random_mutation, random_start
from pep_reinforce.env import MutationEnv
from pep_reinforce.oracle import MHCflurryOracle

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"

FIELDS = [
    "method",
    "n_steps",
    "seed",
    "n",
    "mean_score",
    "median_score",
    "max_score",
    "success_rate",
    "unique_fraction",
    "mean_pairwise_hamming",
    "oracle_calls",
    "calls_per_peptide",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--out", default=str(RESULTS / "baselines.csv"))
    args = parser.parse_args()

    oracle = MHCflurryOracle()
    rows = []

    for seed in range(args.seeds):
        for method_name, fn, n_steps in [
            ("random_start", random_start, 5),
            ("random_mutation", random_mutation, 1),
            ("random_mutation", random_mutation, 5),
            ("random_mutation", random_mutation, 20),
        ]:
            env = MutationEnv(
                oracle=oracle, n_steps=n_steps, success_threshold=args.threshold
            )
            result = fn(env, args.episodes, np.random.default_rng(seed))
            row = {
                "method": method_name,
                "n_steps": n_steps,
                "seed": seed,
                **result.summary(args.threshold),
            }
            rows.append(row)
            print(
                f"{method_name:<16} T={n_steps:<3} seed={seed}  "
                f"mean={row['mean_score']:.4f}  median={row['median_score']:.4f}  "
                f"succ={row['success_rate']:.4f}  "
                f"uniq={row['unique_fraction']:.3f}  "
                f"ham={row['mean_pairwise_hamming']:.2f}  "
                f"calls={row['oracle_calls']}"
            )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\ntotal oracle calls: {oracle.n_calls}")
    print(f"wrote {out}")

    # Aggregate across seeds, which is how any number in the deck must be read.
    print("\nmean over seeds (+- sd):")
    keys = sorted({(r["method"], r["n_steps"]) for r in rows})
    for method_name, n_steps in keys:
        subset = [
            r for r in rows if r["method"] == method_name and r["n_steps"] == n_steps
        ]
        means = np.array([r["mean_score"] for r in subset])
        succ = np.array([r["success_rate"] for r in subset])
        print(
            f"  {method_name:<16} T={n_steps:<3} "
            f"mean={means.mean():.4f}+-{means.std(ddof=1):.4f}  "
            f"succ={succ.mean():.4f}+-{succ.std(ddof=1):.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
