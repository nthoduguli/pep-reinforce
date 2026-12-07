"""SUPPLEMENTAL EXPERIMENT 2 of 2: same-start-state diversity.

    source env.sh
    python scripts/run_diversity_check.py                 # every checkpoint, ~2 min
    python scripts/run_diversity_check.py --cell moving_avg_e0_s0

**What this experiment asks.** Is the diversity in the training log the POLICY's,
or the start states'?

Every batch during training begins at 64 *independent* uniform 9-mers, and
independent random 9-mers are already 8.55 Hamming apart. So a batch of endpoints
inherits spread it did not earn, and the logged number cannot distinguish "the
policy explores" from "the policy walks each start deterministically to its own
endpoint". Holding the start state fixed removes the inheritance: whatever spread
remains is the policy's own.

**Why this is a separate script.** It needs no training -- it reads the weights
that EXPERIMENT 1 saved. That makes it cheap to re-run with different settings
(more starts, more episodes per start) without spending another 256,000 oracle
calls per cell. It also makes the question it answers legible on its own.

**Cost.** n_starts x n_per_start episodes per cell at ~3 oracle calls each:
about 1,500 calls per cell, ~69,000 for all 45. Roughly two minutes, serial, on a
login node. These calls are a MEASUREMENT and are deliberately not charged against
any training budget.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import fixed_start
from pep_reinforce.oracle import MHCflurryOracle
from pep_reinforce.policy import FactorizedPolicy

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "results" / "entropy_sweep" / "checkpoints"
OUT = ROOT / "results" / "diversity_check"

FIELDS = [
    "start_index",
    "start_peptide",
    "n_episodes",
    "unique_fraction",
    "mean_pairwise_hamming",
    "mean_score",
    "success_rate",
]


def evaluate_checkpoint(
    path: pathlib.Path, oracle, n_starts: int, n_per_start: int
) -> list[dict]:
    import torch

    payload = torch.load(path, weights_only=False)
    cfg = payload["config"]
    policy = FactorizedPolicy(
        n_steps=cfg["n_steps"], embed_dim=cfg["embed_dim"], hidden=cfg["hidden"]
    )
    policy.load_state_dict(payload["policy"])
    policy.eval()
    return fixed_start.evaluate(
        policy=policy,
        oracle=oracle,
        n_starts=n_starts,
        n_per_start=n_per_start,
        n_steps=cfg["n_steps"],
        early_stop_threshold=cfg["early_stop_threshold"],
        success_threshold=cfg["success_threshold"],
        # Not the training seed: the probe must not inherit the run's RNG stream,
        # or re-running it from a checkpoint would not reproduce.
        seed=cfg["seed"] + 1,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINTS))
    parser.add_argument("--out-dir", default=str(OUT))
    parser.add_argument("--cell", default=None, help="one cell stem; default: all")
    parser.add_argument("--n-starts", type=int, default=8)
    parser.add_argument("--n-per-start", type=int, default=64)
    args = parser.parse_args()

    ckpt_dir = pathlib.Path(args.checkpoint_dir)
    paths = sorted(ckpt_dir.glob(f"{args.cell}.pt" if args.cell else "*.pt"))
    if not paths:
        parser.error(
            f"no checkpoints in {ckpt_dir}. "
            "Run scripts/submit_entropy_sweep.sbatch first -- this experiment "
            "reads the weights that one saves."
        )

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle = MHCflurryOracle()
    started = time.time()

    print(
        f"{len(paths)} checkpoints, {args.n_starts} starts x {args.n_per_start} "
        f"episodes each",
        flush=True,
    )
    for path in paths:
        rows = evaluate_checkpoint(path, oracle, args.n_starts, args.n_per_start)
        with (out_dir / f"{path.stem}_fixedstart.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        per_start = [r for r in rows if r["start_index"] >= 0]
        pooled = next(r for r in rows if r["start_index"] == -1)
        within = sum(r["mean_pairwise_hamming"] for r in per_start) / len(per_start)
        print(
            f"  {path.stem:<24} within-start {within:5.2f}   "
            f"pooled {pooled['mean_pairwise_hamming']:5.2f}   "
            f"(inflation {pooled['mean_pairwise_hamming'] - within:+.2f})",
            flush=True,
        )

    print(
        f"\n{len(paths)} cells in {(time.time() - started) / 60:.1f} min, "
        f"{oracle.n_calls} oracle calls. Wrote {out_dir}/",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
