#!/usr/bin/env bash
set -eo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -r $ROOT/.linux-env.sh ]]; then
    "$ROOT/install_linux.sh"
fi
source "$ROOT/.linux-env.sh"
if [[ ! -r $AMGX_FOAM_LIBBIN/libamgxFoamSolver.so ]]; then
    "$ROOT/install_linux.sh"
    source "$ROOT/.linux-env.sh"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORK=${OPENFOAM_AMGX_WORK:-/tmp/openfoam-amgx-test}
echo "=================================================================="
echo "[OpenFOAM + AMGX ROCm] 三维顶盖驱动方腔流 (64x64x64 = 262,144 网格)"
echo "同进程直连 libamgxFoamSolver.so -> libamgxsh.so，对比原生 CPU GAMG..."
echo "=================================================================="
python3 "$ROOT/scripts/run_cases.py" --root "$ROOT" --work "$WORK" "$@"
python3 - "$ROOT/openfoam_3d_cavity_results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
cpu = d["runs"]["cpu"]
gpu = d["runs"]["gpu"]
u_err = d["fields"]["U"]["relative_l2"]
p_err = d["fields"]["p"]["relative_l2"]
print("\n---------------- [OpenFOAM 3D 方腔流对账小结] ----------------")
print(f"• 模拟规模   : 64³ = {d['case']['n_cells']:,} 单元, 20 时间步共 {cpu['pressure_calls']} 次压力泊松求解")
print(f"• CPU (GAMG) : 进程总墙钟 {cpu['icoFoam_wall_seconds']:.2f} s | 40次纯压力求解合计 {cpu['pressure_solve_ms']['sum']/1000:.2f} s")
print(f"• GPU (AMGX) : 进程总墙钟 {gpu['icoFoam_wall_seconds']:.2f} s (含ROCm冷启动) | 40次纯压力求解合计 {gpu['pressure_solve_ms']['sum']/1000:.2f} s")
print(f"• 物理场精度 : 三维速度场 U 相对 L2 误差 = {u_err:.2e} | 压力场 p 相对 L2 误差 = {p_err:.2e}")
print("--------------------------------------------------------------")
PY
