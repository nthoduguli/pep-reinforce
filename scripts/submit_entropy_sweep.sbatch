#!/usr/bin/env bash
# SUPPLEMENTAL EXPERIMENT 1 of 2: entropy-coefficient dose-response.
#
#   cd <repo root> && sbatch scripts/submit_entropy_sweep.sbatch
#
# 45 tasks = 5 entropy coefficients {0, 0.01, 0.05, 0.1, 0.3} x 3 baselines
# x 3 seeds, threshold 0.75 only. Entropy is the outermost loop, so tasks 0-8
# retrain the published beta=0 cells and reproduce results/runs/ byte-for-byte.
#
# Writes to results/entropy_sweep/, NOT results/runs/ -- the 54 published runs
# behind RESULTS.md stay exactly as they are. Also saves policy weights, which is
# what EXPERIMENT 2 (scripts/run_diversity_check.py) reads.
#
# Check progress:  squeue -u $USER
# Results:         results/entropy_sweep/runs/<cell>.csv
#                  results/entropy_sweep/checkpoints/<cell>.pt

#SBATCH --job-name=pep-entropy
#SBATCH --array=0-44
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=results/logs/entropy_sweep-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# shellcheck disable=SC1091
source env.sh

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date -Is)"

python scripts/run_entropy_sweep.py --task-id "${SLURM_ARRAY_TASK_ID}" --quiet

echo "task ${SLURM_ARRAY_TASK_ID} finished at $(date -Is)"
