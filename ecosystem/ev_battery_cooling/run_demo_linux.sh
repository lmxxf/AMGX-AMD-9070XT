#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY="$HERE/../pyamgx/.venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$HERE/.cache/matplotlib" MPLBACKEND=Agg
if [[ ! -x "$PY" ]] || ! "$PY" -c 'import pyamgx, numpy, scipy, matplotlib' >/dev/null 2>&1; then
  bash "$HERE/install_linux.sh"
fi
# Cooperating GPU demos share an advisory lock. No build directory is created.
if command -v flock >/dev/null; then
  exec 9>/tmp/amgx_ecosystem_gpu.lock
  echo '正在等待 AMGX 工业演示 GPU 排他锁…'
  flock -x 9
fi
"$PY" -u "$HERE/simulate_battery_plate.py" "$@"
if command -v wslpath >/dev/null 2>&1; then
  echo "👉 WSL2 下可直接弹窗查看高清热流看板图："
  echo "   explorer.exe \"\$(wslpath -w \"$HERE/results/ev_battery_cooling_dashboard.png\")\""
fi
