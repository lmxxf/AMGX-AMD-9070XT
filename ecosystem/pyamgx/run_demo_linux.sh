#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY="$HERE/.venv/bin/python"
SOURCE="$HERE/.upstream/pyamgx"
if [[ ! -x "$PY" ]]; then
  echo "[pyamgx + AMGX] 首次运行未检测到虚拟环境，正在调用 install_linux.sh 自动安装..."
  bash "$HERE/install_linux.sh"
fi
mkdir -p "$HERE/results"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=================================================================="
echo "[pyamgx + AMGX ROCm] 18 项官方单测 + 80x80x80 (51.2万网格) 三维热传导"
echo "=================================================================="
"$PY" "$HERE/run_official_tests.py" --source "$SOURCE" \
  --junit "$HERE/results/linux_official_tests.xml" \
  --ignore="$SOURCE/tests/test_matrix.py" --ignore="$SOURCE/tests/test_vector.py" \
  2>&1 | tee "$HERE/results/linux_official_tests.log"
"$PY" "$HERE/demo_3d_anisotropic_heat.py" --n 80 --label linux-rocm-rx9070xt \
  --repeats 3 --output "$HERE/results/linux_heat80.json" \
  2>&1 | tee "$HERE/results/linux_heat80.log"
"$PY" "$HERE/summarize_linux.py"
