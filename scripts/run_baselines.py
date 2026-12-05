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
    "early_stop",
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
    "successes_per_1k_calls",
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

    # early_stop=None reproduces the fixed-horizon dynamics; 0.75 is the default
    # the env now ships. Both are measured so the REINFORCE comparison can be
    # made against a baseline run under the *same* stopping rule.
    configs = [
        ("random_start", random_start, 5, None),
        ("random_mutation", random_mutation, 1, None),
        ("random_mutation", random_mutation, 5, None),
        ("random_mutation", random_mutation, 20, None),
        ("random_mutation", random_mutation, 5, args.threshold),
        ("random_mutation", random_mutation, 20, args.threshold),
    ]

    for seed in range(args.seeds):
        for method_name, fn, n_steps, early_stop in configs:
            env = MutationEnv(
                oracle=oracle,
                n_steps=n_steps,
                success_threshold=args.threshold,
                early_stop_threshold=early_stop,
            )
            result = fn(env, args.episodes, np.random.default_rng(seed))
            row = {
                "method": method_name,
                "n_steps": n_steps,
                "early_stop": "off" if early_stop is None else f"{early_stop:g}",
                "seed": seed,
                **result.summary(args.threshold),
            }
            rows.append(row)
            print(
                f"{method_name:<16} T={n_steps:<3} stop={row['early_stop']:<5} "
                f"seed={seed}  "
                f"mean={row['mean_score']:.4f}  succ={row['success_rate']:.4f}  "
                f"calls/ep={row['calls_per_peptide']:.2f}  "
                f"succ/1k={row['successes_per_1k_calls']:.2f}  "
                f"uniq={row['unique_fraction']:.3f}"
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
    seen = []
    for row in rows:
        key = (row["method"], row["n_steps"], row["early_stop"])
        if key not in seen:
            seen.append(key)
    for method_name, n_steps, early_stop in seen:
        subset = [
            r
            for r in rows
            if (r["method"], r["n_steps"], r["early_stop"])
            == (method_name, n_steps, early_stop)
        ]

        def spread(field, subset=subset):
            values = np.array([r[field] for r in subset])
            return values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0

        mean_m, mean_s = spread("mean_score")
        succ_m, succ_s = spread("success_rate")
        per1k_m, per1k_s = spread("successes_per_1k_calls")
        calls_m, _ = spread("calls_per_peptide")
        print(
            f"  {method_name:<16} T={n_steps:<3} stop={early_stop:<5} "
            f"mean={mean_m:.4f}+-{mean_s:.4f}  "
            f"succ={succ_m:.4f}+-{succ_s:.4f}  "
            f"calls/ep={calls_m:.2f}  "
            f"succ/1k={per1k_m:.2f}+-{per1k_s:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
