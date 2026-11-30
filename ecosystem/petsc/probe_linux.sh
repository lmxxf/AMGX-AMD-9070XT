#!/usr/bin/env bash
set -euo pipefail
printf '--- host ---\n' 2>/dev/null || true
uname -a
command -v nvcc || true
command -v hipcc || true
mpicc -show
for p in libopenmpi-dev libmpich-dev libopenblas-dev libblas-dev liblapack-dev pkg-config; do dpkg-query -W -f='${binary:Package} ${db:Status-Status}\n' "$p" 2>/dev/null || true; done
ls /usr/lib/x86_64-linux-gnu/libblas.so* /usr/lib/x86_64-linux-gnu/liblapack.so* 2>/dev/null || true
find /home/lmxxf/work/AMGX-AMD-9070XT/build-hip/install/include -maxdepth 1 -type f -printf '%f\n'
grep -E 'CMAKE_NO_MPI|AMGX_WITH_MPI' /home/lmxxf/work/AMGX-AMD-9070XT/build-hip/CMakeCache.txt || true
df -h /tmp
