#!/usr/bin/env python3
"""In-process warmup and steady-state AMGX C API measurement; NumPy only."""
import argparse, ctypes as C, hashlib, json, os, pathlib, platform, statistics, time, shutil
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
CONFIGS=['FGMRES_AGGREGATION','PCG_AGGREGATION_JACOBI','PBICGSTAB_AGGREGATION_W_JACOBI','PBICGSTAB_CLASSICAL_JACOBI','FGMRES_CLASSICAL_AGGRESSIVE_PMIS']

def matrix(n, complex_case=False):
    count=n**3; ids=np.arange(count,dtype=np.int32); z=ids//(n*n); y=ids//n%n; x=ids%n
    mask=np.column_stack((z>0,y>0,x>0,np.ones(count,dtype=bool),x<n-1,y<n-1,z<n-1))
    cols=(ids[:,None]+np.array([-n*n,-n,-1,0,1,n,n*n],dtype=np.int32))[mask].copy()
    row=np.empty(count+1,dtype=np.int32);row[0]=0;np.cumsum(mask.sum(axis=1),out=row[1:])
    stencil=np.array([-1,-1,-1,6,-1,-1,-1],dtype=np.complex128 if complex_case else np.float64)
    if complex_case:stencil[3]=5+0.5j;stencil[2]=-1.25;stencil[4]=-0.75
    vals=np.broadcast_to(stencil,(count,7))[mask].copy()
    exact=None
    if complex_case:
        exact=(((ids%97).astype(np.float64)-48)/64+1j*((ids*7%89).astype(np.float64)-44)/64).astype(np.complex128)
        rhs=apply(exact,n,True)
    else:rhs=np.ones(count,dtype=np.float64)
    return row,cols,vals,np.ascontiguousarray(rhs),exact

def apply(v,n,complex_case=False):
    a=v.reshape(n,n,n);r=(5+.5j if complex_case else 6)*a.copy()
    r[1:]-=a[:-1];r[:-1]-=a[1:];r[:,1:]-=a[:,:-1];r[:,:-1]-=a[:,1:]
    r[:,:,1:]-=(1.25 if complex_case else 1)*a[:,:,:-1]
    r[:,:,:-1]-=(.75 if complex_case else 1)*a[:,:,1:]
    return r.ravel()

class API:
    def __init__(self,path,backend):
        self.dll_directories=[]
        if os.name=='nt':
            for directory in [pathlib.Path(path).resolve().parent,pathlib.Path(os.environ['ROCM'])/'bin']:
                self.dll_directories.append(os.add_dll_directory(str(directory)))
        self.lib=C.CDLL(str(path));P=C.c_void_p;I=C.c_int;Q=C.POINTER(P);IP=C.POINTER(I)
        specs={'initialize':[], 'initialize_plugins':[], 'finalize':[], 'finalize_plugins':[],
          'config_create':[Q,C.c_char_p], 'config_destroy':[P], 'resources_create_simple':[Q,P], 'resources_destroy':[P],
          'matrix_create':[Q,P,I], 'matrix_destroy':[P], 'matrix_upload_all':[P,I,I,I,I,P,P,P,P],
          'vector_create':[Q,P,I], 'vector_destroy':[P], 'vector_upload':[P,I,I,P], 'vector_download':[P,P],
          'solver_create':[Q,P,I,P], 'solver_destroy':[P], 'solver_setup':[P,P], 'solver_solve':[P,P,P],
          'solver_get_status':[P,IP], 'solver_get_iterations_number':[P,IP],
          'solver_get_iteration_residual':[P,I,I,C.POINTER(C.c_double)]}
        for name,args in specs.items():f=getattr(self.lib,'AMGX_'+name);f.argtypes=args;f.restype=I
        if backend=='hip':
            if os.name=='nt':
                candidates=list((pathlib.Path(os.environ['ROCM'])/'bin').glob('amdhip64*.dll'))
                if len(candidates)!=1:raise RuntimeError(f'Expected one HIP runtime DLL, found {candidates}')
                kernel32=C.WinDLL('kernel32',use_last_error=True)
                kernel32.GetModuleHandleW.argtypes=[C.c_wchar_p];kernel32.GetModuleHandleW.restype=P
                handle=kernel32.GetModuleHandleW(candidates[0].name)
                if not handle:raise OSError(C.get_last_error(),'AMGX HIP runtime module not loaded')
                self.runtime=C.CDLL(candidates[0].name,handle=handle);self.sync_fn=self.runtime.hipDeviceSynchronize
                kernel32.GetModuleFileNameW.argtypes=[P,C.c_wchar_p,I];kernel32.GetModuleFileNameW.restype=I
                filename=C.create_unicode_buffer(32768)
                if not kernel32.GetModuleFileNameW(handle,filename,len(filename)):raise OSError(C.get_last_error())
                self.runtime_path=filename.value
            else:
                # AMGX has already loaded its runtime. Resolve that exact mapping,
                # rather than opening an SDK candidate with a different build/hash.
                mapped={line.split(maxsplit=5)[5].strip() for line in pathlib.Path('/proc/self/maps').read_text().splitlines()
                        if len(line.split(maxsplit=5))==6 and '/libamdhip64.so' in line.split(maxsplit=5)[5]}
                if len(mapped)!=1:raise RuntimeError(f'Expected one loaded HIP runtime, found {sorted(mapped)}')
                self.runtime_path=mapped.pop()
                self.runtime=C.CDLL(self.runtime_path);self.sync_fn=self.runtime.hipDeviceSynchronize

        else:self.runtime=C.CDLL('/usr/local/cuda/lib64/libcudart.so');self.sync_fn=self.runtime.cudaDeviceSynchronize
        self.sync_fn.argtypes=[];self.sync_fn.restype=I
        version_fn=getattr(self.runtime,'hipRuntimeGetVersion' if backend=='hip' else 'cudaRuntimeGetVersion')
        version_fn.argtypes=[C.POINTER(I)];version_fn.restype=I;version=I()
        if version_fn(C.byref(version))!=0:raise RuntimeError('Cannot query runtime version')
        self.runtime_version=version.value
        self.call('initialize');self.call('initialize_plugins')
    def call(self,name,*args):
        rc=getattr(self.lib,'AMGX_'+name)(*args)
        if rc:raise RuntimeError(f'AMGX_{name}: {rc}')
    def sync(self):
        rc=self.sync_fn()
        if rc:raise RuntimeError(f'device synchronize: {rc}')
    def close(self):self.call('finalize_plugins');self.call('finalize')

def quiet(cfg):
    if isinstance(cfg,dict):
        for k,v in cfg.items():
            if k in ('print_solve_stats','print_grid_stats','obtain_timings','print_vis_data'):cfg[k]=0
            elif isinstance(v,dict):quiet(v)
    return cfg

def run_case(api,n,name,config,warmups,repeats,complex_case,solutions):
    row,col,val,rhs,exact=matrix(n,complex_case);count=len(rhs);mode=9009 if complex_case else 8193 # 1 + 3*16 + 3*256 + 2*4096
    zero=np.zeros_like(rhs);objects=[]
    def create(kind,*args):
        h=C.c_void_p();api.call('resources_create_simple' if kind=='resources' else kind+'_create',C.byref(h),*args);objects.append((kind,h));return h
    cfg=create('config',json.dumps(config).encode());rsc=create('resources',cfg)
    b=create('vector',rsc,mode);x=create('vector',rsc,mode)
    ptr=lambda v:v.ctypes.data_as(C.c_void_p)
    samples=[];warm=[];solution=np.empty_like(rhs)
    try:
        for index in range(warmups+repeats):
            # Fresh matrix AND solver avoid cached coloring, reordering or hierarchy.
            # Handle creation, host upload and destruction remain outside timing.
            a=C.c_void_p();api.call('matrix_create',C.byref(a),rsc,mode)
            api.call('matrix_upload_all',a,count,len(val),1,1,ptr(row),ptr(col),ptr(val),None)
            api.call('vector_upload',b,count,1,ptr(rhs))
            solver=C.c_void_p();solver_created=False
            try:
                api.call('solver_create',C.byref(solver),rsc,mode,cfg);solver_created=True
                api.call('vector_upload',x,count,1,ptr(zero));api.sync()
                start=time.perf_counter_ns();api.call('solver_setup',solver,a);api.sync();mid=time.perf_counter_ns()
                api.call('solver_solve',solver,b,x);api.sync();end=time.perf_counter_ns()
                status=C.c_int();iterations=C.c_int();api.call('solver_get_status',solver,C.byref(status));api.call('solver_get_iterations_number',solver,C.byref(iterations))
                api.call('vector_download',x,ptr(solution));res=apply(solution,n,complex_case)-rhs
                rel=float(np.linalg.norm(res)/np.linalg.norm(rhs))
                if status.value!=0 or not np.isfinite(rel) or rel>(2e-13 if complex_case else 2*config['solver']['tolerance']):raise RuntimeError(f'{name} N={n}: solver status {status.value}, true residual {rel}')
                last=C.c_double();api.call('solver_get_iteration_residual',solver,iterations.value,0,C.byref(last))
                sample={'setup_ms':(mid-start)/1e6,'solve_ms':(end-mid)/1e6,'total_ms':(end-start)/1e6,'iterations':iterations.value,'status':status.value,'true_relative_residual_l2':rel,'final_residual_api':last.value}
                (warm if index<warmups else samples).append(sample)
                print(json.dumps({'case':name,'n':n,'phase':'warmup' if index<warmups else 'measured','index':index,'sample':sample}),flush=True)
            finally:
                if solver_created:api.call('solver_destroy',solver)
                api.call('matrix_destroy',a)
        key=f'{name}_{n}';solutions.mkdir(parents=True,exist_ok=True);np.save(solutions/(key+'.npy'),solution)
        result={'case':name,'n':n,'rows':count,'nnz':len(val),'mode':'dZZI' if complex_case else 'dDDI',
          'config':config,'warmups':warm,'samples':samples,'median_setup_ms':statistics.median(s['setup_ms'] for s in samples),
          'median_solve_ms':statistics.median(s['solve_ms'] for s in samples),'median_total_ms':statistics.median(s['total_ms'] for s in samples),
          'matrix_sha256':hashlib.sha256(row.tobytes()+col.tobytes()+val.tobytes()).hexdigest(),
          'rhs_sha256':hashlib.sha256(rhs.tobytes()).hexdigest(),'solution_l2':float(np.linalg.norm(solution)),
          'solution_sha256':hashlib.sha256(solution.tobytes()).hexdigest()}
        if exact is not None:result['relative_error_to_manufactured_solution']=float(np.linalg.norm(solution-exact)/np.linalg.norm(exact))
        return result
    finally:
        for kind,h in reversed(objects):api.call(kind+'_destroy',h)

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cuda','hip'],required=True);p.add_argument('--library',required=True)
    p.add_argument('--source',type=pathlib.Path,default=HERE.parents[1]);p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--sizes',nargs='+',type=int,default=[32,64,100]);p.add_argument('--configs',nargs='+',default=CONFIGS)
    p.add_argument('--revision',default='unknown');p.add_argument('--complex',action='store_true');p.add_argument('--complex-only',action='store_true');p.add_argument('--warmups',type=int,default=3);p.add_argument('--repeats',type=int,default=5);a=p.parse_args()
    if a.warmups<2 or a.repeats<5:p.error('at least 2 warmups and 5 measured repetitions are required')
    data=json.loads(a.output.read_text()) if a.output.exists() else {'backend':a.backend,'host':platform.node(),'platform':platform.platform(),'library':str(a.library),'runs':{}}
    fingerprint=hashlib.sha256(pathlib.Path(a.library).read_bytes()).hexdigest()
    if data['runs'] and data.get('library_sha256')!=fingerprint:raise RuntimeError('Cannot mix measurements from different library builds')
    data['library_sha256']=fingerprint;data['source_revision']=a.revision
    api=API(a.library,a.backend)
    data['runtime_version_api']=api.runtime_version
    data['runtime_policy']=getattr(api,'runtime_policy',{})
    if hasattr(api,'runtime_path'):
        data['loaded_runtime_path']=api.runtime_path
        data['loaded_runtime_sha256']=hashlib.sha256(pathlib.Path(api.runtime_path).read_bytes()).hexdigest()
    data['protocol']={'warmups':a.warmups,'measured_repetitions':a.repeats,'fresh_matrix_per_repetition':True,'synchronized_wall_time':True}
    try:
        cases=[(n,name,quiet(json.loads((a.source/'src/configs'/(name+'.json')).read_text())),False) for n in a.sizes for name in a.configs]
        if a.complex_only:cases=[]
        if a.complex or a.complex_only:
            cfg={'config_version':2,'solver':{'scope':'main','solver':'GMRES','preconditioner':{'solver':'NOSOLVER'},'gmres_n_restart':100,'max_iters':1000,'monitor_residual':1,'store_res_history':1,'convergence':'ABSOLUTE','tolerance':1e-11,'norm':'L2','use_scalar_norm':1,'print_solve_stats':0}}
            cases.append((32,'HELMHOLTZ_COMPLEX_GMRES',cfg,True))
        for n,name,cfg,complex_case in cases:
            cfg['solver']['store_res_history']=1
            key=f'{name}_{n}'
            if key in data['runs']:continue
            data['runs'][key]=run_case(api,n,name,cfg,a.warmups,a.repeats,complex_case,a.output.parent/'solutions'/a.backend)
            a.output.write_text(json.dumps(data,indent=2)+'\n')
            archive=a.output.parent/'solutions'/a.output.stem/a.backend;archive.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(a.output.parent/'solutions'/a.backend/(key+'.npy'),archive/(key+'.npy'))
    finally:api.close()
if __name__=='__main__':main()
