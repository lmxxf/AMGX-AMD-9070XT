#!/usr/bin/env bash
set -eo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -r $ROOT/.linux-env.sh ]]; then
    "$ROOT/install_linux.sh"
fi
source "$ROOT/.linux-env.sh"
if [[ ! -r $AMGX_FOAM_LIBBIN/libamgxFoamSolver.so ]]; then
    "$ROOT/install_linux.sh"
    source "$ROOT/.linux-env.sh"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORK=${OPENFOAM_AMGX_WORK:-/tmp/openfoam-amgx-test}
python3 "$ROOT/scripts/run_cases.py" --root "$ROOT" --work "$WORK" "$@"
