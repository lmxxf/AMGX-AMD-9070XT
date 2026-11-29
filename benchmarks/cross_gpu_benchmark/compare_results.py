#!/usr/bin/env python3
"""Compare every full downloaded vector; never compare only rounded samples/hashes."""
import json,pathlib,hashlib,numpy as np
from run_benchmark import CONFIGS
HERE=pathlib.Path(__file__).resolve().parent

def main():
 cuda=json.loads((HERE/'cuda_results.json').read_text());hip=json.loads((HERE/'hip_results.json').read_text())
 expected={f'{name}_{n}' for n in (32,64,100) for name in CONFIGS}|{'HELMHOLTZ_COMPLEX_GMRES_32'}
 assert set(cuda['runs'])==set(hip['runs'])==expected
 comparisons={}
 for key,a in cuda['runs'].items():
  b=hip['runs'][key]
  assert a['matrix_sha256']==b['matrix_sha256'] and a['rhs_sha256']==b['rhs_sha256']
  for run in (a,b):
   assert len(run['warmups'])==3 and len(run['samples'])==5
   assert all(x['status']==0 and x['true_relative_residual_l2']<=(2e-13 if run['mode']=='dZZI' else 2*run['config']['solver']['tolerance']) for x in run['warmups']+run['samples'])
   assert run['rows']==run['n']**3 and run['nnz']==7*run['rows']-6*run['n']**2
  x=np.load(HERE/'solutions/cuda'/(key+'.npy'));y=np.load(HERE/'solutions/hip'/(key+'.npy'))
  assert x.shape==y.shape==(a['rows'],)
  assert hashlib.sha256(x.tobytes()).hexdigest()==a['solution_sha256']
  assert hashlib.sha256(y.tobytes()).hexdigest()==b['solution_sha256']
  relative=float(np.linalg.norm(y-x)/np.linalg.norm(x))
  comparisons[key]={'relative_solution_difference_l2':relative,'cuda_over_hip_setup':a['median_setup_ms']/b['median_setup_ms'],
   'cuda_over_hip_solve':a['median_solve_ms']/b['median_solve_ms'],'cuda_over_hip_total':a['median_total_ms']/b['median_total_ms']}
  if a['mode']=='dZZI':
   np.savez_compressed(HERE/'complex_solutions.npz',cuda=x,hip=y)
   assert relative<1e-11,(key,relative)
   assert a['relative_error_to_manufactured_solution']<1e-11 and b['relative_error_to_manufactured_solution']<1e-11
  print(key,comparisons[key],flush=True)
 output={'measurement':'3 warmups then 5 timed fresh-matrix fresh-solver setup+solve repetitions in the same process; synchronized GPU wall time; medians in ms; creation/upload/destruction excluded',
  'devices':{'cuda':'NVIDIA DGX Spark GB10, CUDA 13.0, sm_121, fatbin sm_120 + sm_121','hip':'AMD Radeon RX 9070 XT, ROCm 10.2, gfx1201'},
  'cuda':cuda,'hip':hip,'comparisons':comparisons}
 (HERE/'cross_gpu_results.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
