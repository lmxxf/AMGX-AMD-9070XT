#!/usr/bin/env python3
"""Capture full official self-contained test suite, preserving nonzero status."""
import argparse,json,pathlib,subprocess,sys,time,os,signal
HERE=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cuda','hip'],required=True);p.add_argument('--launcher',required=True);p.add_argument('--tests',nargs='+');p.add_argument('--tag',default='');p.add_argument('--timeout',type=int,default=600);a=p.parse_args()
(HERE/'logs').mkdir(exist_ok=True)
label=a.backend+(('_'+a.tag) if a.tag else '')
run_dir=HERE/('unit_work_'+label);run_dir.mkdir(exist_ok=True)
# A suite rerun must not inherit upstream worker progress/resume files.
for f in run_dir.glob('.utest*'):
 if f.is_file():f.unlink()
start=time.time()
timed_out=False
with (HERE/'logs'/(label+'_units.log')).open('w') as log:
 command=[str(pathlib.Path(a.launcher).resolve()),'--seed','42','--suppress_color']+(a.tests if a.tests else ['--all'])
 proc=subprocess.Popen(command,cwd=run_dir,stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
 try:rc=proc.wait(timeout=a.timeout)
 except subprocess.TimeoutExpired:
  timed_out=True
  if os.name=='nt':subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,stdout=log,stderr=subprocess.STDOUT)
  else:os.killpg(proc.pid,signal.SIGTERM)
  proc.wait();rc=124
stats=(run_dir/'.utestsnums').read_text() if (run_dir/'.utestsnums').exists() else None
(HERE/(label+'_unit_summary.json')).write_text(json.dumps({'returncode':rc,'timed_out':timed_out,'command':command,'elapsed_seconds':time.time()-start,'upstream_total_failed':stats},indent=2)+'\n')
print(a.backend,'returncode',rc,'stats',stats,flush=True)
sys.exit(rc)
