#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .pip-cache logs
export TMPDIR="$PWD/.tmp" PIP_CACHE_DIR="$PWD/.pip-cache"
python3 -m venv .venv
.venv/bin/python -m pip install setuptools wheel cython==3.3.2 numpy==2.5.5 scipy==1.18.1 pytest==7.4.4 cupy-cuda13x==14.2.0
if [ ! -d upstream ]; then git clone https://github.com/shwina/pyamgx upstream; fi
git -C upstream checkout 6229ff008ee5a264cfc1799eeb2f83d96da0aadc
.venv/bin/python build_pyamgx.py --source upstream --amgx-root ../.. --amgx-build /tmp/amgx-cuda-build --metadata cuda_build_metadata.json
.venv/bin/python run_official_tests.py --source upstream --junit cuda_official_tests_compat.xml --cupy-legacy-sparse
.venv/bin/python prepare_system.py --output heat80_system.npz
.venv/bin/python demo_3d_anisotropic_heat.py --n 80 --label dgx-spark-gb10-aggregation --system heat80_system.npz --amg-algorithm AGGREGATION --output cuda_heat80_aggregation.json --repeats 3
