#!/usr/bin/env bash
# Slurm array job: the ablation grid, one task per cell.
#
#   cd <repo root> && sbatch scripts/submit_grid.sbatch
#
# 54 tasks = 3 baselines x 3 entropy coefficients x 3 seeds x 2 success thresholds.
# Tasks 0-26 are the 0.75 headline grid; 27-53 are the 0.9 robustness arm. The
# stricter threshold costs no extra compute because the budget is fixed in oracle
# CALLS, not episodes.
#
# Each task is ~7 minutes on one CPU and needs no GPU and no internet -- the
# MHCflurry models are read from ./mhcflurry-models, which env.sh points at.
# Run setup.sh on a login node first so that cache exists.
#
# Check progress:  squeue -u $USER
# Results:         results/runs/<baseline>_e<coef>_s<seed>[_t<threshold>].csv
#                  results/runs/<same>_peptides.csv

#SBATCH --job-name=pep-grid
#SBATCH --array=0-53
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=results/logs/grid-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# shellcheck disable=SC1091
source env.sh

# env.sh already pins OMP_NUM_THREADS=1. One oracle call scores at most 64 short
# peptides, so extra threads cost more in contention than they save -- and with
# --cpus-per-task=1 oversubscribing would slow every task on the node.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date -Is)"

python scripts/run_grid.py --task-id "${SLURM_ARRAY_TASK_ID}" --quiet

echo "task ${SLURM_ARRAY_TASK_ID} finished at $(date -Is)"
