#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$SCRIPT_DIR/prefix.env" ]] && source "$SCRIPT_DIR/prefix.env"
PETSC_PREFIX=${PETSC_PREFIX:-/tmp/petsc-amgx-prefix/install}
AMGX_DIR=${AMGX_DIR:-$HOME/work/AMGX-AMD-9070XT/build-hip/install}
ROCM_PATH=${ROCM_PATH:-/opt/rocm/core-10.2}
RUN_DIR=${PETSC_DEMO_RUN_DIR:-/tmp/petsc-amgx-prefix/demo}
mkdir -p "$RUN_DIR" "$SCRIPT_DIR/logs"
export PKG_CONFIG_PATH="$PETSC_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$PETSC_PREFIX/lib:$AMGX_DIR/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg-config --exists PETSc
# On WSL, inspect Windows processes automatically before any GPU execution.
if grep -qi microsoft /proc/sys/kernel/osrelease; then
  /mnt/c/Windows/System32/tasklist.exe /FI 'MEMUSAGE gt 1000000' > "$SCRIPT_DIR/logs/tasklist_before_gpu.log"
  cat "$SCRIPT_DIR/logs/tasklist_before_gpu.log"
  python3 - "$SCRIPT_DIR/logs/tasklist_before_gpu.log" <<'PY'
from pathlib import Path
import re,sys
text=Path(sys.argv[1]).read_bytes().decode(errors='replace')
large=re.findall(r'^([^\r\n]+\.exe)\s+\d+',text,re.M)
allowed={'code.exe','python.exe','clang.exe','clang++.exe'}
unknown=[p for p in large if p.lower() not in allowed]
if unknown:raise SystemExit('Inspect large processes before GPU run: '+repr(unknown))
PY
fi
# The demo itself is C/MPI, not HIP or CUDA source.
read -ra PETSC_CFLAGS <<< "$(pkg-config --cflags PETSc)"
read -ra PETSC_LIBS <<< "$(pkg-config --libs PETSc)"
mpicc -O2 -std=c99 "$SCRIPT_DIR/demo_petsc_amgx.c" "${PETSC_CFLAGS[@]}" "${PETSC_LIBS[@]}" -Wl,-rpath,"$PETSC_PREFIX/lib" -lm -o "$RUN_DIR/demo_petsc_amgx"
N=${N:-64}
"$RUN_DIR/demo_petsc_amgx" -n "$N" -ksp_type fgmres -pc_type gamg -ksp_rtol 1e-8 -metrics "$RUN_DIR/cpu.json" -solution "$RUN_DIR/cpu.petscbin" 2>&1 | tee "$SCRIPT_DIR/logs/cpu_demo.log"
"$RUN_DIR/demo_petsc_amgx" -n "$N" -ksp_type fgmres -pc_type amgx -ksp_rtol 1e-8 -metrics "$RUN_DIR/gpu.json" -reference_solution "$RUN_DIR/cpu.petscbin" -solution "$RUN_DIR/gpu.petscbin" -demo_view 2>&1 | tee "$SCRIPT_DIR/logs/gpu_demo.log"
python3 - "$RUN_DIR" "$SCRIPT_DIR" <<'PY'
import json,sys
from pathlib import Path
run,output=map(Path,sys.argv[1:])
cpu=json.loads((run/'cpu.json').read_text());gpu=json.loads((run/'gpu.json').read_text())
assert cpu['pc_type']=='gamg' and gpu['pc_type']=='amgx'
assert cpu['grid']==gpu['grid']
result={'validated':False,'cpu':cpu,'gpu':gpu,'speedup_solve_only':cpu['median_seconds']/gpu['median_seconds'],'timing':'One warmup and three steady solves; median excludes matrix assembly/setup. Host PETSc AIJ/Vec, real ROCm AMGX preconditioner.','cpu_threads':1,'single_rhs_total_cpu_seconds':cpu['setup_seconds']+cpu['warmup_seconds'],'single_rhs_total_gpu_seconds':gpu['setup_seconds']+gpu['warmup_seconds']}
result['validated']=max(cpu['true_relative_residual'],gpu['true_relative_residual'])<=2e-8 and gpu['relative_l2_error_vs_cpu']<=1e-6
(output/'petsc_amgx_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
if not result['validated']:raise SystemExit('Residual/solution validation failed')
PY
