#!/usr/bin/env python3
"""Capture official C API runs and full-precision solutions via the unmodified DLL API.
Usage: python3 capture_golden.py --build /tmp/amgx-cuda-build
Requires numpy. Generated matrix is kept in /tmp, not committed.
"""
import argparse
import ctypes as C
import hashlib
import json
import pathlib
import re
import subprocess
import time
import numpy as np
from gen_poisson3d_mtx import generate

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
N=32
CONFIGS=['FGMRES_AGGREGATION','PCG_AGGREGATION_JACOBI','PBICGSTAB_CLASSICAL_JACOBI','FGMRES_CLASSICAL_AGGRESSIVE_PMIS','PBICGSTAB_AGGREGATION_W_JACOBI']

def main():
    p=argparse.ArgumentParser();p.add_argument('--build',default='/tmp/amgx-cuda-build');a=p.parse_args()
    build=pathlib.Path(a.build); matrix=pathlib.Path('/tmp/amgx-golden-poisson32.mtx');generate(N,matrix)
    summary={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             'matrix':{'n':N,'rows':N**3,'nnz':7*N**3-6*N*N,'sha256':hashlib.sha256(matrix.read_bytes()).hexdigest(),'rhs':'ones','initial_guess':'zeros','boundary':'Dirichlet zero; diagonal 6; neighbors -1; x fastest'},
             'mode':'dDDI','runs':{},'solution_hash_format':'SHA256 of little-endian float64 solution bytes; run-specific, compare numerically across backends'}
    lib=C.CDLL(str(build/'libamgxsh.so'))
    def call(name,*args):
        rc=getattr(lib,'AMGX_'+name)(*args)
        if rc: raise RuntimeError(f'{name} returned {rc}')
    call('initialize');call('initialize_plugins')
    for name in CONFIGS:
        config=HERE/(name+'.json')
        config.write_bytes((ROOT/'src/configs'/(name+'.json')).read_bytes())
        result=subprocess.run([str(build/'examples/amgx_capi'),'-m',str(matrix),'-c',str(config),'-mode','dDDI'],capture_output=True,text=True)
        (HERE/(name+'.log')).write_text(result.stdout+result.stderr)
        if result.returncode: raise RuntimeError(f'amgx_capi {name}: {result.returncode}')
        if '***Solver Failed' in result.stdout or 'Thrust failure:' in result.stdout:
            summary['runs'][name]={'status':'failed','reason':'Official amgx_capi reported failure despite exit code 0; see log'}
            continue
        cfg,rsc,mtx,b,x,solver=[C.c_void_p() for _ in range(6)]
        call('config_create_from_file',C.byref(cfg),str(config).encode())
        call('config_add_parameters',C.byref(cfg),b'config_version=2, main:store_res_history=1')
        call('resources_create_simple',C.byref(rsc),cfg)
        call('matrix_create',C.byref(mtx),rsc,8193)
        for v in (b,x):call('vector_create',C.byref(v),rsc,8193)
        call('read_system',mtx,b,x,str(matrix).encode())
        call('solver_create',C.byref(solver),rsc,8193,cfg)
        t=time.perf_counter();call('solver_setup',solver,mtx);setup=time.perf_counter()-t
        t=time.perf_counter();call('solver_solve',solver,b,x);elapsed=time.perf_counter()-t
        status=C.c_int();iters=C.c_int()
        call('solver_get_status',solver,C.byref(status));call('solver_get_iterations_number',solver,C.byref(iters))
        if status.value!=0:raise RuntimeError(f'{name} solver status {status.value}')
        values=np.empty(N**3,dtype='<f8');call('vector_download',x,values.ctypes.data_as(C.c_void_p))
        residuals=[]
        for i in range(iters.value+1):
            v=C.c_double();call('solver_get_iteration_residual',solver,i,0,C.byref(v));residuals.append(v.value)
        grid=values.reshape(N,N,N);r=6*grid.copy()-1
        r[1:]-=grid[:-1];r[:-1]-=grid[1:];r[:,1:]-=grid[:,:-1];r[:,:-1]-=grid[:,1:];r[:,:,1:]-=grid[:,:,:-1];r[:,:,:-1]-=grid[:,:,1:]
        samples=[0,1,31,32,1024,16384,16912,32767]
        summary['runs'][name]={'status':status.value,'iterations':iters.value,'residual_history_api':residuals,
          'setup_seconds':setup,'solve_seconds':elapsed,'solution_l2':float(np.linalg.norm(values)),
          'true_residual_l2':float(np.linalg.norm(r)),'true_relative_residual_l2':float(np.linalg.norm(r)/np.sqrt(N**3)),
          'solution_sha256':hashlib.sha256(values.tobytes()).hexdigest(),'samples':{str(i):float(values[i]) for i in samples}}
        for kind,h in [('solver',solver),('vector',x),('vector',b),('matrix',mtx),('resources',rsc),('config',cfg)]:call(kind+'_destroy',h)
    for name, run in summary['runs'].items():
        if run['status'] != 0:
            continue
        log = (HERE/(name+'.log')).read_text()
        run['official_capi'] = {}
        for key, pattern, cast in [
            ('iterations', r'Total Iterations:\s*(\d+)', int),
            ('final_residual_printed', r'Final Residual:\s*([\deE.+-]+)', float),
            ('setup_seconds', r'\n    setup: ([\deE.+-]+)', float),
            ('solve_seconds', r'\n    solve: ([\deE.+-]+)', float)]:
            match = re.search(pattern, log)
            if match is None:
                raise RuntimeError(f'Missing official output: {name} {key}')
            run['official_capi'][key] = cast(match.group(1))
    call('finalize_plugins');call('finalize')
    (HERE/'golden_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
