#!/usr/bin/env python3
"""Optional amd9070 validation helper; the installed plugin is wholly in-process."""
import argparse,base64,pathlib,subprocess,tarfile,io
HERE=pathlib.Path(__file__).resolve().parents[1]
LAB='/tmp/openfoam-amgx-test'
def wsl(script,user='lmxxf',capture=False):
 encoded=base64.b64encode(script.encode()).decode()
 cmd=rf'C:\Windows\System32\wsl.exe -d Ubuntu-24.04 -u {user} -e /bin/bash -lc "echo {encoded} | base64 -d | /bin/bash"'
 return subprocess.run(['ssh','amd9070',cmd],check=True,stdout=subprocess.PIPE if capture else None,stderr=subprocess.STDOUT)
def main():
 p=argparse.ArgumentParser();p.add_argument('--command');p.add_argument('--user',default='lmxxf');p.add_argument('--deploy',action='store_true');p.add_argument('--gpu',action='store_true');p.add_argument('--fetch',action='store_true');a=p.parse_args()
 if a.gpu:
  r=subprocess.run(['ssh','amd9070','tasklist /FI "MEMUSAGE gt 1000000"'],check=True,capture_output=True)
  text=r.stdout.decode('gb18030',errors='replace');print(text,flush=True)
  (HERE/'results/gpu_preflight.log').write_text(text)
  if any(name in text.lower() for name in ['stellar','cyberpunk','eldenring','forza','blackmyth','witcher','monsterhunter']):raise RuntimeError('Large game process present')
 if a.deploy:
  archive=HERE/'project.tar'
  with tarfile.open(archive,'w') as t:
   for name in ['install_linux.sh','run_demo_linux.sh','plugin','case','config','scripts']:
    t.add(HERE/name,arcname=name,filter=lambda ti:None if '__pycache__' in ti.name or '/Make/linux' in ti.name else ti)
  wsl(f'mkdir -p {LAB}/project')
  # Stream archive over SSH directly into the Linux filesystem.
  cmd=rf'C:\Windows\System32\wsl.exe -d Ubuntu-24.04 -u lmxxf -e /bin/bash -lc "tar -xf - -C {LAB}/project"'
  with archive.open('rb') as f:subprocess.run(['ssh','amd9070',cmd],stdin=f,check=True)
  archive.unlink()
 if a.command:wsl(a.command,a.user)
 if a.fetch:
  result=wsl(f'tar -czf - -C {LAB}/project results openfoam_3d_cavity_results.json',capture=True)
  with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as archive:
   for item in archive.getmembers():
    if item.name!='openfoam_3d_cavity_results.json' and item.name!='results' and not item.name.startswith('results/'):
     raise RuntimeError('Unexpected validation artifact: '+item.name)
   archive.extractall(HERE,filter='data')
if __name__=='__main__':main()
