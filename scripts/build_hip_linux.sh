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

extra_args=("${@:2}")
has_arch_arg=0
for arg in "${extra_args[@]}"; do
  if [[ "$arg" == *"AMGX_HIP_ARCHITECTURES"* ]]; then
    has_arch_arg=1
    break
  fi
done

arch_args=()
if [[ $has_arch_arg -eq 0 ]]; then
  detected_arch=""
  if [[ -x "$rocm_root/bin/rocminfo" ]]; then
    detected_arch=$("$rocm_root/bin/rocminfo" 2>/dev/null | grep -oE 'gfx[0-9a-z]{3,}' | grep -v '^gfx000$' | head -n 1 || true)
  elif command -v rocminfo >/dev/null 2>&1; then
    detected_arch=$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-z]{3,}' | grep -v '^gfx000$' | head -n 1 || true)
  fi
  if [[ -n "$detected_arch" ]]; then
    arch_args=("-DAMGX_HIP_ARCHITECTURES=$detected_arch")
    echo "[AMGX-HIP] Auto-detected GPU architecture: $detected_arch"
  fi
fi

echo "[AMGX-HIP] ROCM_ROOT=$rocm_root | CXX=$cxx_compiler | JOBS=$jobs"
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
  -DAMGX_BACKEND=HIP \
  -DAMGX_ROCM_ROOT="$rocm_root" \
  -DCMAKE_C_COMPILER="$c_compiler" \
  -DCMAKE_CXX_COMPILER="$cxx_compiler" \
  -DCMAKE_NO_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$build_dir/install" \
  "${arch_args[@]}" \
  "${extra_args[@]}"

cmake --build "$build_dir" --parallel "$jobs" \
  --target amgx amgxsh amgx_capi amgx_tests_launcher -- -k 0

cmake --install "$build_dir"
echo "[AMGX-HIP] Build & install complete -> $build_dir/install (lib/libamgxsh.so, include/amgx_c.h)"
