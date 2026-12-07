"""Run one grid cell (one threshold, baseline mode, entropy coefficient and seed).

    source env.sh
    python scripts/run_grid.py --baseline moving_avg --entropy-coef 0.01 --seed 0

Writes two files per run into results/runs/:

  <name>.csv           one row per update, the LOG_FIELDS aggregates
  <name>_peptides.csv  the peptides from the last `keep_batches` batches

The second file exists because the aggregates cannot answer "did the policy find
real HLA-A*02:01 biology?". That needs the sequences themselves, and re-running the
grid to recover them would cost more than writing them down once.

Slurm's array job calls this once per task; `--task-id` picks the cell from
configs/grid.yaml so the sbatch file needs no per-cell logic.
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
RESULTS = ROOT / "results" / "runs"

DEFAULT_THRESHOLD = 0.75


def load_grid(path: pathlib.Path) -> list[dict]:
    """Expand configs/grid.yaml into an ordered list of cells.

    Threshold is the outermost loop, so the first len(baseline)*len(entropy)*len(seeds)
    task ids are the original 0.75 grid and keep the mapping they have always had.
    """
    import yaml

    spec = yaml.safe_load(path.read_text())
    thresholds = spec.get("thresholds", [DEFAULT_THRESHOLD])
    cells = []
    for threshold in thresholds:
        for baseline in spec["baseline"]:
            for coef in spec["entropy_coef"]:
                for seed in spec["seeds"]:
                    cells.append(
                        {
                            "threshold": float(threshold),
                            "baseline": baseline,
                            "entropy_coef": float(coef),
                            "seed": int(seed),
                        }
                    )
    return cells


def run_name(config: TrainConfig) -> str:
    """Filename stem. The 0.75 runs keep their original names so earlier results and
    any figure script written against them stay valid; only the new arm is suffixed."""
    stem = config.name
    if config.success_threshold != DEFAULT_THRESHOLD:
        stem = f"{stem}_t{config.success_threshold:g}"
    return stem


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=["none", "moving_avg", "value"])
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="sets BOTH success_threshold and early_stop_threshold (default 0.75)",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        help="0-based index into configs/grid.yaml; overrides the other flags",
    )
    parser.add_argument("--grid", default=str(ROOT / "configs" / "grid.yaml"))
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="default: grid.yaml's lr")
    parser.add_argument("--out-dir", default=str(RESULTS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    spec: dict = {}
    if args.task_id is not None:
        grid_path = pathlib.Path(args.grid)
        import yaml

        spec = yaml.safe_load(grid_path.read_text())
        cells = load_grid(grid_path)
        if not 0 <= args.task_id < len(cells):
            parser.error(f"--task-id must be 0..{len(cells) - 1}")
        cell = cells[args.task_id]
    elif None in (args.baseline, args.entropy_coef, args.seed):
        parser.error("give --task-id, or all of --baseline --entropy-coef --seed")
    else:
        cell = {
            "threshold": (
                args.threshold if args.threshold is not None else DEFAULT_THRESHOLD
            ),
            "baseline": args.baseline,
            "entropy_coef": args.entropy_coef,
            "seed": args.seed,
        }

    # An explicit --threshold wins even in task-id mode, so a single cell can be
    # re-run at a different bar without editing the grid file.
    if args.threshold is not None:
        cell["threshold"] = args.threshold
    threshold = cell.pop("threshold")

    lr = args.lr if args.lr is not None else float(spec.get("lr", 1e-3))
    budget = args.budget if args.budget is not None else int(spec.get("budget", 256_000))

    config = TrainConfig(
        budget=budget,
        lr=lr,
        success_threshold=threshold,
        early_stop_threshold=threshold,
        **cell,
    )
    stem = run_name(config)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}.csv"
    pep_out = out_dir / f"{stem}_peptides.csv"

    print(
        f"=== {stem} ===  budget {config.budget}  lr {config.lr}  "
        f"threshold {threshold:g}",
        flush=True,
    )
    started = time.time()
    trainer = Trainer(config)
    rows = trainer.run(verbose=not args.quiet)
    elapsed = time.time() - started

    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows({k: row[k] for k in LOG_FIELDS} for row in rows)

    with pep_out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["oracle_calls", "peptide", "score"])
        for calls, peptides, scores in trainer.recent_batches:
            for peptide, score in zip(peptides, scores):
                writer.writerow([calls, peptide, f"{float(score):.6f}"])

    last = rows[-1]
    print(
        f"done in {elapsed / 60:.1f} min: {len(rows)} updates, "
        f"{last['oracle_calls']} calls, "
        f"final mean {last['mean_reward']:.4f}, "
        f"success {last['success_rate']:.3f}, "
        f"{last['batch_successes_per_1k_calls']:.0f} succ/1k (batch)",
        flush=True,
    )
    print(f"wrote {out}")
    print(f"wrote {pep_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
