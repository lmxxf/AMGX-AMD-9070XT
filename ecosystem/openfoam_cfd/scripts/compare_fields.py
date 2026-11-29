#!/usr/bin/env python3
"""Compare every internal cell, without pressure gauge alignment or sampling shortcuts."""
import csv,hashlib,json,pathlib,re
import numpy as np
LAB=pathlib.Path('/opt/amgx-openfoam-lab')

def field(path,components):
 text=path.read_text()
 m=re.search(r'internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;',text,re.S)
 if not m:raise ValueError('Missing explicit internal field: '+str(path))
 n=int(m.group(1));v=np.fromstring(m.group(2).replace('(',' ').replace(')',' '),sep=' ')
 if v.size!=n*components:raise ValueError('Field size mismatch: '+str(path))
 return v.reshape(n,components)

def stats(x):
 x=np.asarray(x,dtype=float)
 return {'count':len(x),'min':float(x.min()),'median':float(np.median(x)),'mean':float(x.mean()),'p95':float(np.percentile(x,95)),'max':float(x.max())}

result={'case':{'cells':[64,64,64],'n_cells':262144,'nu':0.01,'lid_velocity':[1,0,0],'length':1,'Re':100,'deltaT':0.005,'steps':20,'endTime':0.1,'PISO_correctors':2,'pressure_tolerance':1e-7,'pressure_relTol':0,'velocity_tolerance':1e-8},'fields':{},'timing':{}}
for name,components in [('U',3),('p',1)]:
 paths=[LAB/'cases'/backend/'0.1'/name for backend in ['cpu','gpu']]
 cpu,gpu=[field(p,components) for p in paths]
 if cpu.shape!=(262144,components) or gpu.shape!=cpu.shape:raise ValueError('Unexpected cell count')
 if not np.isfinite(cpu).all() or not np.isfinite(gpu).all():raise ValueError('Nonfinite flow field')
 d=gpu-cpu
 entry={'relative_l2':float(np.linalg.norm(d)/np.linalg.norm(cpu)), 'max_component_abs_error':float(np.abs(d).max()),'max_cell_euclidean_error':float(np.linalg.norm(d,axis=1).max()),'cpu_l2':float(np.linalg.norm(cpu)),'gpu_l2':float(np.linalg.norm(gpu)),'cpu_sha256_f64le':hashlib.sha256(cpu.astype('<f8').tobytes()).hexdigest(),'gpu_sha256_f64le':hashlib.sha256(gpu.astype('<f8').tobytes()).hexdigest(),'cpu_file_sha256':hashlib.sha256(paths[0].read_bytes()).hexdigest(),'gpu_file_sha256':hashlib.sha256(paths[1].read_bytes()).hexdigest(),'samples':{str(i):{'cpu':cpu[i].tolist(),'gpu':gpu[i].tolist()} for i in [0,63,64,4096,131072,133152,262143]}}
 if name=='p':entry['gauge_alignment_applied']=False
 result['fields'][name]=entry
for backend in ['cpu','gpu']:
 meta=json.loads((LAB/'cases'/(backend+'_timing.json')).read_text())
 result['timing'][backend+'_icoFoam_wall_seconds']=meta[backend+'_icoFoam_wall_seconds']
 log=(LAB/'cases'/backend/'icoFoam.log').read_text()
 residuals=re.findall(r'(?:GAMG|AMGX):\s+Solving for p, Initial residual = ([\deE.+-]+), Final residual = ([\deE.+-]+), No Iterations (\d+)',log)
 if len(residuals)!=40:raise ValueError(f'{backend} has {len(residuals)} pressure solves, expected 40')
 result[backend+'_pressure_solves']=[{'initial':float(a),'final':float(b),'iterations':int(c)} for a,b,c in residuals]
 result[backend+'_final_continuity']=re.findall(r'time step continuity errors.*',log)[-1]
rows=list(csv.DictReader((LAB/'gpu_timings.csv').open()))
if len(rows)!=40 or any(int(r['n'])!=262144 or int(r['status'])!=0 for r in rows):raise ValueError('Daemon trace does not match 40 successful cavity solves')
result['timing']['gpu_solve_ms_all']=stats([r['solve_ms'] for r in rows]);result['timing']['gpu_solve_ms_warm_excluding_first']=stats([r['solve_ms'] for r in rows[1:]])
result['timing']['gpu_upload_ms']=stats([r['upload_ms'] for r in rows]);result['timing']['gpu_setup_ms_nonzero']=stats([r['setup_ms'] for r in rows if int(r['action'])!=0])
result['matrix_actions']={name:sum(int(r['action'])==action for r in rows) for name,action in [('initial_setup',1),('coefficient_replace_resetup',2),('rhs_x_only',0)]}
result['timing']['end_to_end_cpu_over_gpu_ratio']=result['timing']['cpu_icoFoam_wall_seconds']/result['timing']['gpu_icoFoam_wall_seconds']
result['environment']={'OpenFOAM':'Ubuntu noble 1912.200626-2build3; DP/Int32','GPU':'RX 9070 XT gfx1201','ROCm':'Windows 10.2 SDK; existing amgxsh.dll','CPU_solver':'GAMG','GPU_solver':'PCG + aggregation AMG + BLOCK_JACOBI','transport':'WSL2 NAT host gateway TCP; persistent connection','matrix_compare':'Exact CSR pattern and float64 coefficient equality every call','stopping':'AMGX L1 ABSOLUTE 1e-7 on b/normFactor and x0/normFactor, then x multiplied by normFactor; verified using OpenFOAM true normalized L1 residual'}
(LAB/'openfoam_3d_cavity_results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['fields','timing','matrix_actions']},indent=2))
