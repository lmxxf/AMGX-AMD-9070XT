#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY="$HERE/.venv/bin/python"
SOURCE="$HERE/.upstream/pyamgx"
test -x "$PY" || { echo '请先运行 install_linux.sh' >&2; exit 1; }
mkdir -p "$HERE/results"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# These two complete files require CuPy. Run all remaining official tests,
# without editing upstream tests, substituting APIs, or filtering assertions.
"$PY" "$HERE/run_official_tests.py" --source "$SOURCE" \
  --junit "$HERE/results/linux_official_tests.xml" \
  --ignore="$SOURCE/tests/test_matrix.py" --ignore="$SOURCE/tests/test_vector.py" \
  2>&1 | tee "$HERE/results/linux_official_tests.log"
"$PY" "$HERE/demo_3d_anisotropic_heat.py" --n 80 --label linux-rocm-rx9070xt \
  --repeats 3 --output "$HERE/results/linux_heat80.json" \
  2>&1 | tee "$HERE/results/linux_heat80.log"
"$PY" "$HERE/summarize_linux.py"
