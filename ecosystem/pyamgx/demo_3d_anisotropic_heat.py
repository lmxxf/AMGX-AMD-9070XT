"""512k-DOF heterogeneous anisotropic heat equation, independent residual checks.

Interior grid on (0,1)^3, homogeneous Dirichlet boundary; harmonic face fluxes.
K = material(x,y,z) * diag(100,1,0.1). Material has a 10x slab and 0.1x sphere.
Raw CSR uses ~44.6 MB; construction <1 GB. FGMRES(30) basis ~254 MB;
AMG working storage is expected below 2 GB, within the RX 9070 XT's 16 GB.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import cg, LinearOperator
from runtime_env import activate


def assemble(n):
    h = 1.0 / (n + 1)
    z,y,x = np.meshgrid(np.arange(1,n+1)*h,np.arange(1,n+1)*h,np.arange(1,n+1)*h,indexing='ij')
    material = np.where(x < 0.5,1.0,10.0)
    material[((x-.3)**2+(y-.5)**2+(z-.5)**2) < .12**2] = .1
    ids = np.arange(n**3,dtype=np.int32).reshape(n,n,n)
    diagonal = np.zeros(n**3)
    rows, cols, vals = [], [], []
    for axis,k in [(2,100.0),(1,1.0),(0,.1)]:
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        left,right=tuple(left),tuple(right)
        u,v=ids[left].ravel(),ids[right].ravel()
        a,b=material[left].ravel(),material[right].ravel()
        flux=(2*a*b/(a+b))*k/h**2
        np.add.at(diagonal,u,flux);np.add.at(diagonal,v,flux)
        rows.extend([u,v]);cols.extend([v,u]);vals.extend([-flux,-flux])
        for face in [0,-1]:
            plane=[slice(None)]*3;plane[axis]=face;plane=tuple(plane)
            diagonal[ids[plane].ravel()] += material[plane].ravel()*k/h**2
    rows.append(ids.ravel());cols.append(ids.ravel());vals.append(diagonal)
    A=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n**3,n**3)).tocsr()
    A.sort_indices()
    b=(1+20*np.exp(-((x-.35)**2+(y-.4)**2+(z-.6)**2)/.015)).ravel()
    assert A.nnz == 7*n**3-6*n*n
    assert (A-A.T).nnz == 0 and np.all(A.diagonal()>0)
    signature=hashlib.sha256()
    for array in [A.indptr,A.indices,A.data,b]:signature.update(array.tobytes())
    return A,b,signature.hexdigest()


def gpu_sync():
    """Select the runtime actually linked by pyamgx; never mask sync failures."""
    if os.name == 'nt':
        candidates = [(r'C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin\amdhip64_7.dll', 'hipDeviceSynchronize')]
    else:
        # pyamgx has been imported before this call: /proc identifies whether
        # its direct libamgxsh dependency loaded HIP or CUDA into this process.
        loaded = Path('/proc/self/maps').read_text()
        if 'libamdhip64.so' in loaded:
            paths = [line.split()[-1] for line in loaded.splitlines()
                     if 'libamdhip64.so' in line and line.split()[-1].startswith('/')]
            candidates = [(p, 'hipDeviceSynchronize') for p in dict.fromkeys(paths)]
            candidates += [('/opt/rocm/core-10.2/lib/libamdhip64.so', 'hipDeviceSynchronize'),
                           ('libamdhip64.so', 'hipDeviceSynchronize')]
        elif 'libcudart.so' in loaded:
            paths = [line.split()[-1] for line in loaded.splitlines()
                     if 'libcudart.so' in line and line.split()[-1].startswith('/')]
            candidates = [(p, 'cudaDeviceSynchronize') for p in dict.fromkeys(paths)]
        else:
            raise RuntimeError('pyamgx has not loaded a supported HIP/CUDA runtime')
    errors = []
    for path, symbol in candidates:
        try:
            lib = ctypes.CDLL(path)
            fn = getattr(lib, symbol)
            break
        except (OSError, AttributeError) as error:
            errors.append(f'{path}: {error}')
    else:
        raise RuntimeError('Cannot load GPU synchronization runtime: ' + '; '.join(errors))
    fn.restype = ctypes.c_int
    fn.argtypes = []
    def sync():
        status = fn()
        if status:
            raise RuntimeError(f'{symbol} failed: {status}')
    sync.runtime = str(lib._name)
    return sync


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--n',type=int,default=80)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--rtol',type=float,default=1e-8)
    p.add_argument('--system',type=Path)
    p.add_argument('--amg-algorithm',choices=['CLASSICAL','AGGREGATION'],default='CLASSICAL')
    a=p.parse_args()
    activate()
    import pyamgx
    t=time.perf_counter()
    if a.system:
        with np.load(a.system) as pack:
            A=sparse.csr_matrix((pack['data'],pack['indices'],pack['indptr']),shape=(a.n**3,a.n**3))
            b=pack['b']
        digest=hashlib.sha256()
        for array in [A.indptr,A.indices,A.data,b]:digest.update(array.tobytes())
        signature=digest.hexdigest()
    else:
        A,b,signature=assemble(a.n)
    assembly_s=time.perf_counter()-t
    normb=np.linalg.norm(b)
    result={'label':a.label,'platform':platform.platform(),'processor':platform.processor(),'numpy':np.__version__,'scipy':scipy.__version__,'pyamgx':str(pyamgx.__file__),'api_version':pyamgx.get_api_version(),'grid':[a.n]*3,'dof':A.shape[0],'nnz':A.nnz,'csr_bytes':A.data.nbytes+A.indices.nbytes+A.indptr.nbytes,'system_sha256':signature,'rtol':a.rtol,'assembly_seconds':assembly_s,'cpu_threads':1,'boundary':'zero Dirichlet','conductivity':'material * diag(100,1,0.1); slab 1->10, spherical inclusion 0.1','timing':'CPU solve incl. callbacks; GPU synchronized solve only, excludes upload/setup/warmup'}
    invdiag=1/A.diagonal();M=LinearOperator(A.shape,matvec=lambda x:invdiag*x,dtype=np.float64)
    iterations=0
    def count(_):
        nonlocal iterations
        iterations+=1
    t=time.perf_counter();cpu,info=cg(A,b,rtol=a.rtol,atol=0,maxiter=20000,M=M,callback=count);cpu_s=time.perf_counter()-t
    cpu_res=float(np.linalg.norm(A@cpu-b)/normb)
    result['cpu']={'solver':'SciPy CG + Jacobi','seconds':cpu_s,'iterations':iterations,'info':int(info),'true_relative_residual':cpu_res}
    print('CPU',result['cpu'],flush=True)
    if info!=0 or cpu_res>2*a.rtol:
        a.output.write_text(json.dumps(result,indent=2));raise RuntimeError('CPU failed convergence')
    np.save(a.output.with_suffix('.cpu.npy'),cpu)
    config={'config_version':2,'determinism_flag':1,'solver':{'solver':'FGMRES','gmres_n_restart':30,'max_iters':1500,'tolerance':a.rtol,'norm':'L2','convergence':'RELATIVE_INI','monitor_residual':1,'store_res_history':1,'print_solve_stats':0,'preconditioner':{'solver':'AMG','algorithm':'CLASSICAL','selector':'PMIS','interpolator':'D2','smoother':'MULTICOLOR_GS','max_iters':1,'max_levels':20,'min_coarse_rows':16,'coarse_solver':'DENSE_LU_SOLVER','presweeps':1,'postsweeps':1,'cycle':'V'}}}
    if a.amg_algorithm=='AGGREGATION':
        config['solver']['preconditioner'].update(algorithm='AGGREGATION',selector='SIZE_2',smoother='MULTICOLOR_DILU',presweeps=0,postsweeps=2)
    result['amgx_config']=config
    sync=gpu_sync();result['gpu_sync_runtime']=sync.runtime;pyamgx.initialize()
    objects=[]
    try:
        cfg=pyamgx.Config().create(json.dumps(config));objects.append(cfg)
        resources=pyamgx.Resources().create_simple(cfg);objects.append(resources)
        matrix=pyamgx.Matrix().create(resources);objects.append(matrix)
        rhs=pyamgx.Vector().create(resources);objects.append(rhs)
        x=pyamgx.Vector().create(resources);objects.append(x)
        solver=pyamgx.Solver().create(resources,cfg);objects.append(solver)
        t=time.perf_counter();matrix.upload_CSR(A);rhs.upload(b);x.upload(np.zeros_like(b));sync();upload_s=time.perf_counter()-t
        t=time.perf_counter();solver.setup(matrix);sync();setup_s=time.perf_counter()-t
        t=time.perf_counter();solver.solve(rhs,x,zero_initial_guess=True);sync();warmup_s=time.perf_counter()-t
        if solver.status!='success':raise RuntimeError('Warmup solver status: '+solver.status)
        times=[];niters=[]
        for _ in range(a.repeats):
            x.upload(np.zeros_like(b));sync()
            t=time.perf_counter();solver.solve(rhs,x,zero_initial_guess=True);sync();times.append(time.perf_counter()-t)
            niters.append(solver.iterations_number)
            if solver.status!='success':raise RuntimeError('Steady solver status: '+solver.status)
        gpu=x.download();gpu_res=float(np.linalg.norm(A@gpu-b)/normb)
        relative_error=float(np.linalg.norm(gpu-cpu)/np.linalg.norm(cpu))
        gpu_s=float(np.median(times))
        result['gpu']={'solver':'pyamgx FGMRES(30) + '+a.amg_algorithm+' AMG','mode':'dDDI','status':solver.status,'upload_seconds':upload_s,'setup_seconds':setup_s,'warmup_seconds':warmup_s,'steady_seconds':times,'median_seconds':gpu_s,'iterations':niters,'true_relative_residual':gpu_res,'relative_l2_error_vs_cpu':relative_error,'speedup_solve_only':cpu_s/gpu_s,'end_to_end_setup_first_solve_seconds':upload_s+setup_s+warmup_s}
        np.save(a.output.with_suffix('.cpu.npy'),cpu);np.save(a.output.with_suffix('.gpu.npy'),gpu)
        result['validated']=bool(gpu_res<=2*a.rtol and relative_error<=1e-6)
        a.output.write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2),flush=True)
        if not result['validated']:raise RuntimeError('Independent residual/solution agreement failed')
    except Exception as error:
        result['error']=repr(error);a.output.write_text(json.dumps(result,indent=2));raise
    finally:
        for obj in reversed(objects):obj.destroy()
        pyamgx.finalize()

if __name__=='__main__':main()
