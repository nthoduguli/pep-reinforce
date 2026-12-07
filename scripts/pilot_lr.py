"""Learning-rate pilot. Training oracle only -- never the held-out one.

    source env.sh && python scripts/pilot_lr.py

SPEC.md: "Fix learning rate, batch size, T and network size after one short pilot
on the training oracle only. Do not tune anything on the held-out oracle."

Batch (64), T (5) and the network are fixed by the spec and by the timing
measurements, so the only free knob is the learning rate. We pick on *sample
efficiency* -- calls to reach a 75% success rate -- rather than on final success
rate, because the policy saturates well inside the budget and final numbers
cannot separate the candidates.

Sample efficiency is the stated criterion, but it is NOT what fixed the rate:
the two fastest cells reach threshold by collapsing policy entropy, which would
confound the entropy ablation. configs/*.yaml pin 3e-3 -- the lowest rate that
works -- and the script says so when its criterion disagrees. See
docs/PAPER_OUTLINE.md, Decision 6.

Writes results/pilot_lr.csv, overwriting it, so run it with every rate at once.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce.reinforce import TrainConfig, Trainer

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"


def calls_to_threshold(rows: list[dict], threshold: float) -> float:
    """Oracle calls until success rate first reaches `threshold`; nan if never."""
    for row in rows:
        if row["success_rate"] >= threshold:
            return float(row["oracle_calls"])
    return float("nan")


# What configs/grid.yaml and configs/entropy_sweep.yaml actually use.
CHOSEN_LR = 3e-3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=30000)
    # The full swept range, so the bare command reproduces results/pilot_lr.csv.
    # It was once {3e-4, 1e-3, 3e-3} with the upward extension run separately, and
    # because this script OVERWRITES its CSV the committed file ended up holding
    # only the second half -- the rows that reject 6e-3 and 1e-2, without the rows
    # that justify choosing 3e-3. Keep all six here.
    parser.add_argument(
        "--lrs", type=float, nargs="+",
        default=[3e-4, 1e-3, 3e-3, 6e-3, 1e-2, 3e-2],
    )
    parser.add_argument("--target", type=float, default=0.75)
    args = parser.parse_args()

    rows = []
    for lr in args.lrs:
        cfg = TrainConfig(
            baseline="moving_avg", entropy_coef=0.01, lr=lr, budget=args.budget, seed=0
        )
        log = Trainer(cfg).run()
        tail = log[-5:]
        row = {
            "lr": lr,
            "updates": len(log),
            "oracle_calls": log[-1]["oracle_calls"],
            "final_mean_reward": float(np.mean([r["mean_reward"] for r in tail])),
            "final_success_rate": float(np.mean([r["success_rate"] for r in tail])),
            "calls_to_50pct": calls_to_threshold(log, 0.50),
            "calls_to_75pct": calls_to_threshold(log, args.target),
            "final_entropy": float(np.mean([r["entropy"] for r in tail])),
            "final_unique_fraction": float(
                np.mean([r["unique_fraction"] for r in tail])
            ),
        }
        rows.append(row)
        print(
            f"lr={lr:<8g} updates={row['updates']:>4} "
            f"mean={row['final_mean_reward']:.4f} "
            f"succ={row['final_success_rate']:.3f} "
            f"calls@50%={row['calls_to_50pct']:>8.0f} "
            f"calls@75%={row['calls_to_75pct']:>8.0f} "
            f"H={row['final_entropy']:.2f} "
            f"uniq={row['final_unique_fraction']:.3f}",
            flush=True,
        )

    out = RESULTS / "pilot_lr.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    finite = [r for r in rows if not np.isnan(r["calls_to_75pct"])]
    if finite:
        best = min(finite, key=lambda r: r["calls_to_75pct"])
        print(
            f"\nfastest to {args.target:.0%} success: lr={best['lr']:g}, in "
            f"{best['calls_to_75pct']:.0f} calls"
        )
        # Sample efficiency alone does not settle this, and the configs do NOT
        # follow it. The faster rates reach threshold by collapsing the policy:
        # final entropy falls 0.87 -> 0.50 -> 0.19 across 3e-3, 6e-3, 1e-2. An
        # optimiser that drives the policy near-deterministic on its own would
        # confound the entropy ablation, which is the project's main experiment.
        # Without this note the script's own output contradicts configs/*.yaml
        # with no explanation, which is how a reader concludes the config is stale.
        if abs(best["lr"] - CHOSEN_LR) > 1e-12:
            chosen = next((r for r in rows if abs(r["lr"] - CHOSEN_LR) < 1e-12), None)
            detail = (
                f" (H {chosen['final_entropy']:.2f} at {CHOSEN_LR:g} vs "
                f"{best['final_entropy']:.2f} at {best['lr']:g})"
                if chosen is not None else ""
            )
            print(
                f"NOTE: configs/*.yaml pin lr={CHOSEN_LR:g}, NOT the fastest cell. "
                f"The faster rates get there by collapsing policy entropy"
                f"{detail}, which would confound the entropy ablation. "
                f"This is a judgment call, not the criterion above -- see "
                f"docs/PAPER_OUTLINE.md, Decision 6."
            )
    else:
        print(f"\nno lr reached {args.target:.0%} within {args.budget} calls")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
