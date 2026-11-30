#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY="$HERE/../pyamgx/.venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
export MPLCONFIGDIR="$HERE/.cache/matplotlib"
if [[ ! -x "$PY" ]] || ! "$PY" -c 'import pyamgx, numpy, scipy' >/dev/null 2>&1; then
  bash "$HERE/../pyamgx/install_linux.sh"
fi
"$PY" -m pip install --disable-pip-version-check 'matplotlib>=3.8,<4'
PYTHONPATH="$HERE" "$PY" -c 'from simulate_battery_plate import chinese_font; print("中文字体：", chinese_font(download=True))'
echo "Demo 4 安装完成；所有 Python 依赖均位于 pyamgx/.venv，AMGX 库未改动。"
