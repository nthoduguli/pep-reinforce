#!/usr/bin/env bash
# Create the venv, install deps, fetch MHCflurry models, and smoke-test the oracle.
#
# RUN THIS ON A LOGIN NODE (it needs internet for pip and the model download).
# Compute nodes then only read ./.venv and ./mhcflurry-models, both of which live
# on the shared filesystem next to this script.
#
#   bash setup.sh
#
# Afterwards, in any shell (login or compute):
#   source env.sh

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(pwd)"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 11) else 1)'; then
        PYTHON_BIN="$(command -v "$candidate")"
        break
      fi
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: need Python 3.11+. Set PYTHON_BIN=/path/to/python3.11 and re-run." >&2
  exit 1
fi
echo "==> Using $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

# --- venv ------------------------------------------------------------------
if [[ ! -x .venv/bin/python ]]; then
  echo "==> Creating venv at $PROJECT_DIR/.venv"
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip wheel

echo "==> Installing requirements (torch CPU wheel is ~200 MB; takes a few minutes)"
python -m pip install --quiet -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# --- MHCflurry models ------------------------------------------------------
# Keep the model cache inside the project so compute nodes with no internet and
# no shared $HOME can still find it. env.sh exports the same path.
export MHCFLURRY_DOWNLOADS_DIR="$PROJECT_DIR/mhcflurry-models"
mkdir -p "$MHCFLURRY_DOWNLOADS_DIR"

# --release is required here, not optional: with a custom MHCFLURRY_DOWNLOADS_DIR
# there is no release recorded in the directory yet, and the fetch aborts with
# "No release defined" unless we name one. Pinned so re-running setup.sh on
# another node cannot silently pick up different model weights.
MHCFLURRY_RELEASE="${MHCFLURRY_RELEASE:-2.3.0}"

echo "==> Fetching models_class1_presentation (release $MHCFLURRY_RELEASE)"
echo "    into $MHCFLURRY_DOWNLOADS_DIR"
mhcflurry-downloads fetch models_class1_presentation --release "$MHCFLURRY_RELEASE"

echo "==> Installed model sets:"
mhcflurry-downloads list 2>/dev/null | sed -n '1,12p' || true

# --- smoke test ------------------------------------------------------------
echo
echo "==> Smoke test: scoring a few 9-mers"
python -m pep_reinforce.smoke_test

echo
echo "==> setup.sh finished. In new shells run:  source env.sh"
