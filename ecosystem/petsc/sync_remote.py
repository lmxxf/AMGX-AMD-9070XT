"""Copy only this adapter directory to WSL scratch; never touch the AMGX tree."""
from pathlib import Path
import subprocess,tarfile
r=Path(__file__).resolve().parent
with tarfile.open(r/'adapter.tar','w') as t:
    for name in ['install_linux.sh','probe_linux.sh','patches','demo_petsc_amgx.c','run_demo_linux.sh','verify_linux.py']:
        t.add(r/name,arcname=name)
subprocess.run(['scp',str(r/'adapter.tar'),'amd9070:D:/AMGX-Lab/petsc-linux-lab/adapter.tar'],check=True)
subprocess.run(['ssh','amd9070',r'C:\Windows\System32\wsl.exe -d Ubuntu-24.04 -u lmxxf -e mkdir -p /tmp/petsc-amgx-prefix/tooling'],check=True)
subprocess.run(['ssh','amd9070',r'C:\Windows\System32\wsl.exe -d Ubuntu-24.04 -u lmxxf -e tar -C /tmp/petsc-amgx-prefix/tooling -xf /mnt/d/AMGX-Lab/petsc-linux-lab/adapter.tar'],check=True)
