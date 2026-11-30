#!/usr/bin/env bash
# Build PETSc's official PCAMGX against a read-only ROCm AMGX installation.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORK_ROOT=${PETSC_AMGX_WORK_ROOT:-/tmp/petsc-amgx-prefix}
PREFIX=${PETSC_PREFIX:-$WORK_ROOT/install}
AMGX_DIR=${AMGX_DIR:-$HOME/work/AMGX-AMD-9070XT/build-hip/install}
ROCM_PATH=${ROCM_PATH:-$(dirname "$(dirname "$(command -v hipcc)")")}
TAG=v3.21.6
COMMIT=7f9a73a39755cd41bcb45634b94adb47ebe00f3b
ARCH=arch-rocm-amgx
SOURCE=$WORK_ROOT/src/petsc-$TAG
JOBS=${JOBS:-8}
mkdir -p "$WORK_ROOT" "$SCRIPT_DIR/logs"
[[ -f "$AMGX_DIR/lib/libamgxsh.so" && -f "$AMGX_DIR/include/amgx_c.h" ]] || { echo "Set AMGX_DIR to an existing AMGX install" >&2; exit 1; }
[[ -f "$ROCM_PATH/include/hip/hip_runtime.h" && -f "$ROCM_PATH/lib/libamdhip64.so" ]] || { echo "Set ROCM_PATH to the ROCm SDK root" >&2; exit 1; }
[[ "$PREFIX" != "$AMGX_DIR" && "$PREFIX" != / && "$WORK_ROOT" != / ]] || { echo 'Unsafe prefix' >&2; exit 1; }
# Source ~200 MB; release objects/libraries should fit under 2 GB. No SDK builds.
AVAIL_KB=$(df -Pk "$WORK_ROOT" | awk 'END {print $4}')
(( AVAIL_KB > 2097152 )) || { echo 'Need at least 2 GiB scratch space' >&2; exit 1; }
missing=()
for p in build-essential git python3 pkg-config libopenmpi-dev libopenblas-dev; do
  [[ $(dpkg-query -W -f='${db:Status-Status}' "$p" 2>/dev/null || true) == installed ]] || missing+=("$p")
done
if ((${#missing[@]})); then
  echo "Installing minimal build dependencies: ${missing[*]}"
  if (( EUID == 0 )); then APT=(); elif [[ -t 0 ]]; then APT=(sudo); else APT=(sudo -n); fi
  "${APT[@]}" apt-get update
  "${APT[@]}" apt-get install -y --no-install-recommends "${missing[@]}"
fi
command -v mpicc >/dev/null
command -v mpicxx >/dev/null
command -v pkg-config >/dev/null
AMGX_HASH=$(sha256sum "$AMGX_DIR/lib/libamgxsh.so" | awk '{print $1}')
PATCH=$SCRIPT_DIR/patches/petsc-v3.21.6-rocm-amgx.patch
PATCH_HASH=$(sha256sum "$PATCH" | awk '{print $1}')
export LD_LIBRARY_PATH="$AMGX_DIR/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ROCM_PATH
if [[ -f "$PREFIX/.petsc-amgx-stamp" && -f "$PREFIX/lib/libpetsc.so" ]] && [[ $(cat "$PREFIX/.petsc-amgx-stamp") == "$COMMIT $PATCH_HASH $AMGX_HASH" ]]; then
  echo "Reusing verified install: $PREFIX"
else
  if [[ ! -d "$SOURCE/.git" ]]; then
    mkdir -p "$(dirname "$SOURCE")"
    git clone --depth 1 --branch "$TAG" https://gitlab.com/petsc/petsc.git "$SOURCE"
  fi
  [[ $(git -C "$SOURCE" rev-parse HEAD) == "$COMMIT" ]] || { echo 'Unexpected PETSc revision' >&2; exit 1; }
  if git -C "$SOURCE" apply --check "$PATCH"; then
    git -C "$SOURCE" apply "$PATCH"
  else
    git -C "$SOURCE" apply --reverse --check "$PATCH" || { echo 'Source does not match the pinned patch' >&2; exit 1; }
  fi
  (
    cd "$SOURCE"
    python3 ./configure PETSC_ARCH="$ARCH" --prefix="$PREFIX" \
      --with-debugging=0 --with-fc=0 --with-fortran-bindings=0 --with-x=0 \
      --with-mpi=1 --with-cc=mpicc --with-cxx=mpicxx \
      --with-cuda=0 --with-hip=0 --with-64-bit-indices=0 \
      --with-scalar-type=real --with-precision=double \
      --with-shared-libraries=1 --with-single-library=1 --with-openmp=0 \
      --with-c2html=0 --with-sowing=0 \
      --with-amgx-dir="$AMGX_DIR" \
      --with-blaslapack-lib=-lopenblas \
      'COPTFLAGS=-O2' 'CXXOPTFLAGS=-O2' 'CXXFLAGS=-std=c++17' \
      "LDFLAGS=-Wl,-rpath,$AMGX_DIR/lib -Wl,-rpath,$ROCM_PATH/lib" \
      2>&1 | tee "$SCRIPT_DIR/logs/configure.log"
    make PETSC_DIR="$SOURCE" PETSC_ARCH="$ARCH" -j "$JOBS" all 2>&1 | tee "$SCRIPT_DIR/logs/build.log"
    make PETSC_DIR="$SOURCE" PETSC_ARCH="$ARCH" install 2>&1 | tee "$SCRIPT_DIR/logs/install.log"
  )
  cp "$SOURCE/$ARCH/lib/petsc/conf/configure.log" "$SCRIPT_DIR/logs/configure-details.log"
  printf '%s\n' "$COMMIT $PATCH_HASH $AMGX_HASH" > "$PREFIX/.petsc-amgx-stamp"
fi
# Cleanup only this script's pinned, dedicated PETSc build tree after installation.
if [[ -d "$SOURCE/$ARCH" ]]; then
  du -sh "$SOURCE/$ARCH" | tee "$SCRIPT_DIR/logs/build_size_before_cleanup.log"
  rm -rf -- "$SOURCE/$ARCH"
fi
[[ $(sha256sum "$AMGX_DIR/lib/libamgxsh.so" | awk '{print $1}') == "$AMGX_HASH" ]] || { echo 'Read-only AMGX library changed!' >&2; exit 1; }
printf 'export PETSC_PREFIX=%q\nexport AMGX_DIR=%q\nexport ROCM_PATH=%q\n' "$PREFIX" "$AMGX_DIR" "$ROCM_PATH" > "$SCRIPT_DIR/prefix.env"
python3 - "$PREFIX" "$SOURCE" "$COMMIT" "$AMGX_HASH" <<'PY'
import json,sys,os
from pathlib import Path
prefix,source,commit,amgx_hash=sys.argv[1:]
p=Path(prefix)
meta={'petsc_tag':'v3.21.6','petsc_commit':commit,'prefix':prefix,'source':source,'amgx_sha256_before_and_after':amgx_hash,'amgx_read_only':True,'cuda_enabled':False,'full_petsc_hip_backend_enabled':False,'pcamgx_backend':'ROCm HIP runtime, host AIJ/Vec bridge','mpi':True,'build_objects_remaining':len(list(Path(source).glob('arch-rocm-amgx/**/*.o'))),'installed_library_exists':(p/'lib/libpetsc.so').exists()}
Path(os.environ.get('PETSC_PROVENANCE_FILE', str(p/'petsc_amgx_install.json'))).write_text(json.dumps(meta,indent=2))
PY
cp "$PREFIX/petsc_amgx_install.json" "$SCRIPT_DIR/petsc_amgx_install.json"
du -sh "$SOURCE" "$PREFIX" | tee "$SCRIPT_DIR/logs/final_disk_usage.log"
echo "Installed: $PREFIX/lib/libpetsc.so; intermediates removed."
