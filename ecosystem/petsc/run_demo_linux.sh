#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$SCRIPT_DIR/prefix.env" ]] && source "$SCRIPT_DIR/prefix.env"
PETSC_PREFIX=${PETSC_PREFIX:-/tmp/petsc-amgx-prefix/install}
AMGX_DIR=${AMGX_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)/build-hip/install}
ROCM_PATH=${ROCM_PATH:-/opt/rocm/core-10.2}
RUN_DIR=${PETSC_DEMO_RUN_DIR:-/tmp/petsc-amgx-prefix/demo}

if [[ ! -f "$PETSC_PREFIX/lib/pkgconfig/PETSc.pc" ]]; then
  echo "[PETSc + AMGX] 首次运行未检测到 PETSc 安装目录，正在调用 install_linux.sh 构建..."
  bash "$SCRIPT_DIR/install_linux.sh"
  [[ -f "$SCRIPT_DIR/prefix.env" ]] && source "$SCRIPT_DIR/prefix.env"
fi

mkdir -p "$RUN_DIR" "$SCRIPT_DIR/logs"
export PKG_CONFIG_PATH="$PETSC_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$PETSC_PREFIX/lib:$AMGX_DIR/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg-config --exists PETSc

echo "=================================================================="
echo "[PETSc v3.21.6 + AMGX ROCm] 原生命令行 -pc_type amgx 三维泊松对账"
echo "对比单核 CPU (-pc_type gamg) vs AMD GPU (-pc_type amgx)..."
echo "=================================================================="
read -ra PETSC_CFLAGS <<< "$(pkg-config --cflags PETSc)"
read -ra PETSC_LIBS <<< "$(pkg-config --libs PETSc)"
mpicc -O2 -std=c99 "$SCRIPT_DIR/demo_petsc_amgx.c" "${PETSC_CFLAGS[@]}" "${PETSC_LIBS[@]}" -Wl,-rpath,"$PETSC_PREFIX/lib" -lm -o "$RUN_DIR/demo_petsc_amgx"
N=${N:-64}
"$RUN_DIR/demo_petsc_amgx" -n "$N" -ksp_type fgmres -pc_type gamg -ksp_rtol 1e-8 -metrics "$RUN_DIR/cpu.json" -solution "$RUN_DIR/cpu.petscbin" 2>&1 | tee "$SCRIPT_DIR/logs/cpu_demo.log"
"$RUN_DIR/demo_petsc_amgx" -n "$N" -ksp_type fgmres -pc_type amgx -ksp_rtol 1e-8 -metrics "$RUN_DIR/gpu.json" -reference_solution "$RUN_DIR/cpu.petscbin" -solution "$RUN_DIR/gpu.petscbin" -demo_view 2>&1 | tee "$SCRIPT_DIR/logs/gpu_demo.log"
python3 - "$RUN_DIR" "$SCRIPT_DIR" <<'PY'
import json, sys
from pathlib import Path
run, output = map(Path, sys.argv[1:])
cpu = json.loads((run / 'cpu.json').read_text())
gpu = json.loads((run / 'gpu.json').read_text())
assert cpu['pc_type'] == 'gamg' and gpu['pc_type'] == 'amgx'
assert cpu['grid'] == gpu['grid']
speedup = cpu['median_seconds'] / gpu['median_seconds']
result = {
    'validated': max(cpu['true_relative_residual'], gpu['true_relative_residual']) <= 2e-8 and gpu['relative_l2_error_vs_cpu'] <= 1e-6,
    'cpu': cpu, 'gpu': gpu, 'speedup_solve_only': speedup,
    'timing': 'One warmup and three steady solves; median excludes matrix assembly/setup.',
    'cpu_threads': 1,
    'single_rhs_total_cpu_seconds': cpu['setup_seconds'] + cpu['warmup_seconds'],
    'single_rhs_total_gpu_seconds': gpu['setup_seconds'] + gpu['warmup_seconds'],
}
(output / 'petsc_amgx_results.json').write_text(json.dumps(result, indent=2) + '\n')
print("\n---------------- [PETSc -pc_type amgx 对账小结] ----------------")
print(f"• 方程规模       : {cpu['grid'][0]}³ = {cpu['dof']:,} 自由度 ({cpu['nnz']:,} 非零元)")
print(f"• CPU (-pc gamg) : 稳态单次求解中位数 {cpu['median_seconds']*1000:.2f} ms")
print(f"• GPU (-pc amgx) : 稳态单次求解中位数 {gpu['median_seconds']*1000:.2f} ms (稳态提速 {speedup:.2f}x)")
print(f"• 解向量相对误差 : {gpu['relative_l2_error_vs_cpu']:.2e} (验证通过: {result['validated']})")
print("----------------------------------------------------------------")
if not result['validated']:
    raise SystemExit('Residual/solution validation failed')
PY
