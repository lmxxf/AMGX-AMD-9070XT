#!/usr/bin/env python3
"""Sync/build/run only the isolated utest lab. GPU runs always inspect tasklist first."""
import argparse, pathlib, subprocess, tarfile
ROOT=pathlib.Path(__file__).resolve().parents[2]
HERE=pathlib.Path(__file__).resolve().parent
REMOTE='D:/AMGX-Lab/utest-lab'
ROCM=r'C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
def ssh(cmd, **kw): return subprocess.run(['ssh','amd9070',cmd],check=True,**kw)
def guard():
    r=ssh('tasklist /FI "MEMUSAGE gt 1000000"',capture_output=True)
    text=r.stdout.decode('gb18030',errors='replace');print(text,flush=True)
    with (HERE/'logs/remote_process_checks.log').open('a') as f:f.write(text+'\n')
    games=('stellar','cyberpunk','blackmyth','eldenring','forza','horizon','monsterhunter','witcher','baldur','kingdomcome','ghostof')
    if any(x in text.lower() for x in games):raise RuntimeError('Large game process present; stop before GPU execution')
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['build','run']);p.add_argument('--jobs',type=int,default=10);p.add_argument('--command');a=p.parse_args()
 if a.action=='build':
  archive=HERE/'sync.tar'
  with tarfile.open(archive,'w') as tar:
   for name in ['CMakeLists.txt','ReleaseVersion.txt','include','src','external','examples']:
    tar.add(ROOT/name,arcname='source/'+name)
   tar.add(HERE,arcname='benchmark',filter=lambda ti:None if any(part.startswith(('unit_work_','unit_debug_')) or part in ('logs','solutions','sync.tar','__pycache__','sequence_probe') for part in pathlib.PurePosixPath(ti.name).parts) else ti)
  ssh('cmd /c "if not exist D:\\AMGX-Lab\\utest-lab mkdir D:\\AMGX-Lab\\utest-lab"')
  subprocess.run(['scp',str(archive),'amd9070:'+REMOTE+'/sync.tar'],check=True);archive.unlink()
  cmd='\r\n'.join(['@echo off','setlocal',r'call "D:\DLSSNR-Lab\build-tools\VC\Auxiliary\Build\vcvars64.bat" >nul', 'if errorlevel 1 exit /b 1',f'set "ROCM={ROCM}"',f'set "PATH=C:\\Strata-Lab\\Strata\\.venv\\Scripts;{ROCM}\\bin;{ROCM}\\lib\\llvm\\bin;%PATH%"',r'cd /d D:\AMGX-Lab\utest-lab','tar -xf sync.tar','if errorlevel 1 exit /b 1','cmake -S source -B hip-build -G Ninja -DAMGX_BACKEND=HIP -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release -DAMGX_BUILD_SELF_CONTAINED_TESTS=ON -DCMAKE_C_COMPILER="%ROCM%/lib/llvm/bin/clang.exe" -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DAMGX_ROCM_ROOT="%ROCM%"','if errorlevel 1 exit /b 1',f'cmake --build hip-build --parallel {a.jobs} --target amgxsh amgx_capi amgx_tests_launcher','exit /b %ERRORLEVEL%',''])
  script=HERE/'build_remote.cmd';script.write_bytes(cmd.encode())
  subprocess.run(['scp',str(script),'amd9070:'+REMOTE+'/build.cmd'],check=True)
  ssh(r'cmd /c D:\AMGX-Lab\utest-lab\build.cmd')
 else:
  guard()
  if not a.command: p.error('--command is required for run')
  env=f'set "ROCM={ROCM}" && set "PATH=!ROCM!\\bin;D:\\AMGX-Lab\\utest-lab\\hip-build;!PATH!" && cd /d D:\\AMGX-Lab\\utest-lab && '+a.command
  ssh('cmd /v:on /c "'+env+'"')
if __name__=='__main__':main()
