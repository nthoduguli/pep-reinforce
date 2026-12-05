# Source this in any shell (login or compute node) before running anything:
#   source env.sh
#
# Keeping the model cache inside the project is what makes compute nodes work: they
# have no internet, so MHCflurry must never try to download at import time.

_PEP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MHCFLURRY_DOWNLOADS_DIR="$_PEP_DIR/mhcflurry-models"

# MHCflurry/torch default to grabbing every core. One oracle call scores <=64 short
# peptides, so threads cost more in contention than they save. Slurm array jobs with
# --cpus-per-task=1 especially need this.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

# shellcheck disable=SC1091
source "$_PEP_DIR/.venv/bin/activate"

export PYTHONPATH="$_PEP_DIR${PYTHONPATH:+:$PYTHONPATH}"
unset _PEP_DIR
