#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=${1:-"$source_dir/build-hip"}

if [[ -n "${ROCM_PATH:-}" ]]; then
  rocm_root="$ROCM_PATH"
elif [[ -d /opt/rocm && ! -d /opt/rocm/include ]] && compgen -G "/opt/rocm/core-*" > /dev/null; then
  rocm_root=$(ls -d /opt/rocm/core-* | sort -V | tail -n 1)
else
  rocm_root="/opt/rocm"
fi

if [[ -x "$rocm_root/bin/amdclang++" ]]; then
  c_compiler="$rocm_root/bin/amdclang"
  cxx_compiler="$rocm_root/bin/amdclang++"
elif [[ -x "$rocm_root/llvm/bin/clang++" ]]; then
  c_compiler="$rocm_root/llvm/bin/clang"
  cxx_compiler="$rocm_root/llvm/bin/clang++"
else
  c_compiler="gcc"
  cxx_compiler="$rocm_root/bin/hipcc"
fi

jobs=${AMGX_JOBS:-$(nproc)}

echo "[AMGX-HIP] ROCM_ROOT=$rocm_root | CXX=$cxx_compiler | JOBS=$jobs"
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
  -DAMGX_BACKEND=HIP \
  -DAMGX_ROCM_ROOT="$rocm_root" \
  -DCMAKE_C_COMPILER="$c_compiler" \
  -DCMAKE_CXX_COMPILER="$cxx_compiler" \
  -DCMAKE_NO_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$build_dir/install" \
  "${@:2}"

cmake --build "$build_dir" --parallel "$jobs" \
  --target amgx amgxsh amgx_capi amgx_tests_launcher -- -k 0

cmake --install "$build_dir"
echo "[AMGX-HIP] Build & install complete -> $build_dir/install (lib/libamgxsh.so, include/amgx_c.h)"
