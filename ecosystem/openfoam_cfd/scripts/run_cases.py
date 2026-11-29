#!/usr/bin/env python3
"""Run identical serial icoFoam cases. Requires scripts/env.sh environment."""
import argparse,json,os,pathlib,re,shutil,subprocess,time
p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=64);p.add_argument('--steps',type=int,default=20);p.add_argument('--only',choices=['cpu','gpu','both'],default='both');a=p.parse_args()
lab=pathlib.Path('/opt/amgx-openfoam-lab');project=lab/'project';cases=lab/'cases';cases.mkdir(exist_ok=True)
meta={}
for backend in ['cpu','gpu']:
 if a.only!='both' and backend!=a.only:continue
 case=cases/backend
 if case.exists():shutil.rmtree(case)
 shutil.copytree(project/'case',case)
 mesh=case/'system/blockMeshDict';mesh.write_text(mesh.read_text().replace('(64 64 64)',f'({a.n} {a.n} {a.n})'))
 control=case/'system/controlDict';control.write_text(control.read_text().replace('endTime 0.1;',f'endTime {a.steps*.005:.8g};').replace('writeInterval 20;',f'writeInterval {a.steps};'))
 if backend=='gpu':
  control.write_text(control.read_text()+'\nlibs ("libamgxFoamSolver.so");\n')
  f=case/'system/fvSolution';f.write_text(f.read_text().replace('solver GAMG;','solver AMGX;'))
 for exe in ['blockMesh','icoFoam']:
  t=time.perf_counter()
  with (case/(exe+'.log')).open('w') as log:subprocess.run([exe,'-case',str(case)],stdout=log,stderr=subprocess.STDOUT,check=True)
  meta[backend+'_'+exe+'_wall_seconds']=time.perf_counter()-t
 (cases/(backend+'_timing.json')).write_text(json.dumps(meta,indent=2)+'\n')
 print(json.dumps(meta),flush=True)
