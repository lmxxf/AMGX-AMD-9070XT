#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=${1:-/tmp/amgx-hip-build}
rocm_root=${ROCM_PATH:-/opt/rocm}
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
  -DAMGX_BACKEND=HIP -DAMGX_ROCM_ROOT="$rocm_root" \
  -DCMAKE_CXX_COMPILER="$rocm_root/bin/hipcc" \
  -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release "${@:2}"
cmake --build "$build_dir" --parallel "${AMGX_JOBS:-8}" \
  --target amgxsh amgx_capi amgx_tests_launcher
