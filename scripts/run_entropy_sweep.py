"""SUPPLEMENTAL EXPERIMENT 1 of 2: entropy-coefficient dose-response.

    source env.sh
    python scripts/run_entropy_sweep.py --task-id 0        # one cell
    sbatch scripts/submit_entropy_sweep.sbatch             # all 45, in parallel

**What this experiment asks.** The published grid swept beta in {0, 0.01, 0.05}
and found a small effect. That is a claim about the range, not about beta. This
sweep extends outward to 0.1 and 0.3 to find the shape of the response: the
prediction is that at large beta the entropy term dominates the return term and
the policy stops converging. If it does not, "small effect" was the wrong summary.

**What it does.** Trains exactly as scripts/run_grid.py does -- same estimator,
same budget, same seeds -- and additionally saves the policy weights.

**What it does NOT do.** It does not measure diversity. That is EXPERIMENT 2,
scripts/run_diversity_check.py, which reads the checkpoints this script writes.
The two were one script once; they were split because a reader could not tell
which numbers came from which question.

Output goes to results/entropy_sweep/, never results/runs/, so the 54 published
cells behind RESULTS.md are untouched.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce.reinforce import LOG_FIELDS, TrainConfig, Trainer

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "entropy_sweep"
CONFIG = ROOT / "configs" / "entropy_sweep.yaml"


def load_grid(path: pathlib.Path) -> list[dict]:
    """Expand the config. Entropy coefficient is the OUTERMOST loop, so tasks 0-8
    are the beta=0 cells that should reproduce results/runs/ exactly."""
    import yaml

    spec = yaml.safe_load(path.read_text())
    return [
        {
            "baseline": baseline,
            "entropy_coef": float(coef),
            "seed": int(seed),
            "threshold": float(spec["thresholds"][0]),
        }
        for coef in spec["entropy_coef"]
        for baseline in spec["baseline"]
        for seed in spec["seeds"]
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--grid", default=str(CONFIG))
    parser.add_argument("--out-dir", default=str(OUT))
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    import yaml

    grid_path = pathlib.Path(args.grid)
    spec = yaml.safe_load(grid_path.read_text())
    cells = load_grid(grid_path)
    if not 0 <= args.task_id < len(cells):
        parser.error(f"--task-id must be 0..{len(cells) - 1}")
    cell = cells[args.task_id]
    threshold = cell.pop("threshold")

    config = TrainConfig(
        budget=args.budget if args.budget is not None else int(spec["budget"]),
        lr=float(spec["lr"]),
        success_threshold=threshold,
        early_stop_threshold=threshold,
        **cell,
    )
    stem = config.name

    out_dir = pathlib.Path(args.out_dir)
    runs_dir = out_dir / "runs"
    ckpt_dir = out_dir / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== {stem} ===  budget {config.budget}  lr {config.lr}  "
        f"threshold {threshold:g}",
        flush=True,
    )
    started = time.time()
    trainer = Trainer(config)
    rows = trainer.run(verbose=not args.quiet)
    elapsed = time.time() - started

    with (runs_dir / f"{stem}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows({k: row[k] for k in LOG_FIELDS} for row in rows)

    with (runs_dir / f"{stem}_peptides.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["oracle_calls", "peptide", "score"])
        for calls, peptides, scores in trainer.recent_batches:
            for peptide, score in zip(peptides, scores):
                writer.writerow([calls, peptide, f"{float(score):.6f}"])

    trainer.save_checkpoint(ckpt_dir / f"{stem}.pt")

    last = rows[-1]
    print(
        f"done in {elapsed / 60:.1f} min: {len(rows)} updates, "
        f"{trainer.oracle.n_calls} calls, final mean {last['mean_reward']:.4f}, "
        f"success {last['success_rate']:.3f}, entropy {last['entropy']:.3f}",
        flush=True,
    )
    print(f"wrote {runs_dir / f'{stem}.csv'} and checkpoint")
    return 0


if __name__ == "__main__":
    sys.exit(main())
