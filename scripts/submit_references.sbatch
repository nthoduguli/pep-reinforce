#!/usr/bin/env bash
# Slurm array job: the budget-matched reference methods.
#
#   cd <repo root> && sbatch scripts/submit_references.sbatch
#
# 9 tasks:
#   0-2  random_search, seeds 0-2            (threshold-independent: never halts early)
#   3-5  greedy hill-climb, seeds 0-2, 0.75
#   6-8  greedy hill-climb, seeds 0-2, 0.9
#
# random_search needs only one run per seed because it does not early-stop, so its
# sample is unbiased at any threshold and can be re-scored from the saved per-peptide
# file. Greedy halts at the threshold it ran under, so it needs one run per threshold.
#
# Results: results/references/<stem>.csv plus appended lines in summary.csv

#SBATCH --job-name=pep-refs
#SBATCH --array=0-8
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=results/logs/refs-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# shellcheck disable=SC1091
source env.sh
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

TASK="${SLURM_ARRAY_TASK_ID}"

if [ "$TASK" -le 2 ]; then
    METHOD=random_search
    SEED="$TASK"
    THRESHOLD=0.75
elif [ "$TASK" -le 5 ]; then
    METHOD=greedy
    SEED=$((TASK - 3))
    THRESHOLD=0.75
else
    METHOD=greedy
    SEED=$((TASK - 6))
    THRESHOLD=0.9
fi

echo "task ${TASK}: ${METHOD} seed ${SEED} threshold ${THRESHOLD} on $(hostname) at $(date -Is)"

python scripts/run_references.py \
    --method "$METHOD" --seed "$SEED" --threshold "$THRESHOLD"

echo "task ${TASK} finished at $(date -Is)"
