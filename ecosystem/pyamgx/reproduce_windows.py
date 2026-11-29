"""Run from this folder's Python venv. Writes remotely only to pyamgx-lab.

Official test failures remain failures; PDE execution is independent of them.
No CuPy stand-in, patched Cython binding, or library rebuild is used.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
ROOT=Path(__file__).resolve().parent
REMOTE='D:/AMGX-Lab/pyamgx-lab'
REV='6229ff008ee5a264cfc1799eeb2f83d96da0aadc'
p=argparse.ArgumentParser(__doc__);p.add_argument('--host',default='amd9070');a=p.parse_args()
logs=ROOT/'logs';logs.mkdir(exist_ok=True)

def run(args,log,required=True):
    with (logs/log).open('w') as out:
        rc=subprocess.run(args,stdout=out,stderr=subprocess.STDOUT).returncode
    print(log,rc,flush=True)
    if required and rc:raise subprocess.CalledProcessError(rc,args)
    return rc

def remote(command,log,required=True):
    return run(['ssh',a.host,'cmd /c "cd /d D:\\AMGX-Lab\\pyamgx-lab && '+command+'"'],log,required)

def gpu_guard(tag):
    text=subprocess.check_output(['ssh',a.host,'tasklist /FI "MEMUSAGE gt 1000000"']).decode(errors='replace')
    (logs/f'windows_tasklist_{tag}.log').write_text(text)
    processes=re.findall(r'^([^\r\n]+\.exe)\s+\d+',text,re.M)
    allowed={'python.exe','clang++.exe','clang.exe','lld-link.exe'}
    unknown=[name for name in processes if name.lower() not in allowed]
    if unknown:raise RuntimeError('Inspect large processes before GPU execution: '+repr(unknown))

if not (ROOT/'upstream').exists():
    subprocess.run(['git','clone','https://github.com/shwina/pyamgx',str(ROOT/'upstream')],check=True)
subprocess.run(['git','-C',str(ROOT/'upstream'),'cat-file','-e',REV],check=True)
subprocess.run([sys.executable,str(ROOT/'prepare_system.py'),'--output',str(ROOT/'heat80_system.npz')],check=True)
with (ROOT/'sync.tar').open('wb') as out:
    subprocess.run(['git','-C',str(ROOT/'upstream'),'archive','--format=tar','--prefix=pyamgx-src/',REV],stdout=out,check=True)
with tarfile.open(ROOT/'sync.tar','a') as archive:
    for name in ['build_pyamgx.py','build_windows.cmd','runtime_env.py','run_official_tests.py','demo_3d_anisotropic_heat.py','heat80_system.npz']:
        archive.add(ROOT/name,arcname=name)
subprocess.run(['ssh',a.host,'cmd /c "if not exist D:\\AMGX-Lab\\pyamgx-lab mkdir D:\\AMGX-Lab\\pyamgx-lab"'],check=True)
subprocess.run(['scp',str(ROOT/'sync.tar'),f'{a.host}:{REMOTE}/sync.tar'],check=True)
remote('tar -xf sync.tar && build_windows.cmd','windows_build.log')
gpu_guard('before_official_tests')
env='set "TEMP=D:\\AMGX-Lab\\pyamgx-lab\\temp" && set "TMP=D:\\AMGX-Lab\\pyamgx-lab\\temp" && '
base=env+'.venv\\Scripts\\python.exe run_official_tests.py --source pyamgx-src '
raw=remote(base+'--junit official_tests.xml','windows_official_tests.log',False)
gpu_guard('before_compat_tests')
compat=remote(base+'--junit official_tests_compat.xml --windows-tempfiles --continue-on-collection-errors','windows_full_official_tests_compat.log',False)
gpu_guard('before_pde')
remote(env+'.venv\\Scripts\\python.exe demo_3d_anisotropic_heat.py --n 80 --label rx9070xt --system heat80_system.npz --output hip_heat80_shared.json --repeats 3','windows_heat80_shared.log')
for name in ['windows_build_metadata.json','windows_build_metadata.setup.patch','official_tests.xml','official_tests_compat.xml','hip_heat80_shared.json','hip_heat80_shared.cpu.npy','hip_heat80_shared.gpu.npy']:
    subprocess.run(['scp',f'{a.host}:{REMOTE}/{name}',str(ROOT/name)],check=True)
(ROOT/'windows_run_exit_codes.json').write_text(json.dumps({'official_tests':raw,'official_tests_platform_compat':compat,'pde':0},indent=2))
# The overall validation must not masquerade as green if the official suite failed.
sys.exit(0 if raw==0 else 1)
