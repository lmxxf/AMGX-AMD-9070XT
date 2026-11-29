#!/usr/bin/env python3
"""End-to-end amd9070 reproduction. --prepare installs official Ubuntu packages.
All working files stay in the two dedicated lab directories; the prebuilt AMGX
DLL/import library/header are read-only dependencies. No AMGX rebuild is run.
"""
import argparse,csv,io,json,pathlib,re,subprocess,tarfile,tempfile,time
ROOT=pathlib.Path(__file__).resolve().parents[1]
LAB='D:/AMGX-Lab/openfoam-lab'
WSL=r'C:\Windows\System32\wsl.exe -d Ubuntu-24.04 -u root -e '

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--host',default='amd9070');p.add_argument('--prepare',action='store_true');a=p.parse_args()
    results=ROOT/'results';results.mkdir(exist_ok=True)
    def remote(command,log=None,check=True):
        r=subprocess.run(['ssh',a.host,command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if log:(results/log).write_bytes(r.stdout)
        if check and r.returncode:raise RuntimeError(command+'\n'+r.stdout.decode(errors='replace'))
        return r
    def wsl(command,log=None):
        return remote(WSL+'bash -lc "'+command+'"',log)
    def scp(source,target):subprocess.run(['scp',source,target],check=True)
    remote('cmd /c "if not exist D:\\AMGX-Lab\\openfoam-lab mkdir D:\\AMGX-Lab\\openfoam-lab"')
    # Refuse any >1 GB process except the two expected OS/WSL containers.
    raw=remote('tasklist /FI "MEMUSAGE gt 1000000" /FO CSV /NH','gpu_preflight.csv').stdout.decode(errors='replace')
    names=[r[0] for r in csv.reader(io.StringIO(raw)) if r and len(r)>2]
    suspicious=[n for n in names if n.lower() not in ('memory compression','vmmemwsl','vmmem')]
    if suspicious:raise RuntimeError('Large processes require inspection before GPU work: '+str(suspicious))
    with tempfile.TemporaryDirectory() as tmp:
        archive=pathlib.Path(tmp)/'project.tar'
        with tarfile.open(archive,'w') as t:
            for name in ['daemon','plugin','case','scripts']:t.add(ROOT/name,arcname=name)
        scp(str(archive),a.host+':'+LAB+'/project.tar')
    remote('cmd /c "cd /d D:\\AMGX-Lab\\openfoam-lab && tar -xf project.tar"')
    if a.prepare:wsl('bash /mnt/d/AMGX-Lab/openfoam-lab/scripts/prepare_wsl.sh','prepare.log')
    wsl('mkdir -p /opt/amgx-openfoam-lab/project; cp -r /mnt/d/AMGX-Lab/openfoam-lab/daemon /mnt/d/AMGX-Lab/openfoam-lab/plugin /mnt/d/AMGX-Lab/openfoam-lab/case /mnt/d/AMGX-Lab/openfoam-lab/scripts /opt/amgx-openfoam-lab/project/')
    remote(r'cmd /c D:\AMGX-Lab\openfoam-lab\daemon\build.cmd','daemon_build.log')
    wsl('bash /opt/amgx-openfoam-lab/project/scripts/build_plugin.sh','plugin_build.log')
    # Find the actual current NAT gateway, rather than assuming a fixed WSL IP.
    routes=wsl('ip route').stdout.decode();host=re.search(r'default via (\d+\.\d+\.\d+\.\d+)',routes).group(1)
    before=remote(r'powershell -NoProfile -Command "(Get-FileHash D:\AMGX-Lab\hip-build\amgxsh.dll -Algorithm SHA256).Hash"').stdout.decode().strip()
    daemon=None
    with (results/'daemon_session.log').open('wb') as session:
        try:
            daemon=subprocess.Popen(['ssh',a.host,r'powershell -NoProfile -ExecutionPolicy Bypass -File D:\AMGX-Lab\openfoam-lab\daemon\start.ps1 -BindIP '+host],stdout=session,stderr=subprocess.STDOUT)
            ready=False
            for _ in range(30):
                if daemon.poll() is not None:raise RuntimeError('Daemon exited; inspect daemon_session.log')
                ping=remote(WSL+'python3 /mnt/d/AMGX-Lab/openfoam-lab/scripts/transport_probe.py --host '+host,check=False)
                if ping.returncode==0:ready=True;break
                time.sleep(1)
            if not ready:raise RuntimeError('Daemon not reachable')
            remote(WSL+'python3 /mnt/d/AMGX-Lab/openfoam-lab/scripts/transport_probe.py','transport.json')
            wsl('bash /opt/amgx-openfoam-lab/project/scripts/run_wsl.sh','run_cases.log')
            wsl('cp /mnt/d/AMGX-Lab/openfoam-lab/gpu_timings.csv /opt/amgx-openfoam-lab/gpu_timings.csv; python3 /opt/amgx-openfoam-lab/project/scripts/compare_fields.py','comparison.log')
        finally:
            stop=remote(WSL+'python3 /mnt/d/AMGX-Lab/openfoam-lab/scripts/transport_probe.py --host '+host+' --stop','shutdown.log',check=False)
            if daemon:
                try:daemon.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    # Kill only the PID recorded by our dedicated launcher and only
                    # if its executable path is the one owned by this lab.
                    remote(r'''powershell -NoProfile -Command "$p=Get-Process -Id (Get-Content D:\AMGX-Lab\openfoam-lab\daemon.pid) -ErrorAction SilentlyContinue; if ($p -and $p.Path -eq 'D:\AMGX-Lab\openfoam-lab\amgx_gpu_daemon.exe') { Stop-Process -Id $p.Id }"''',check=False)
                    daemon.terminate();daemon.wait(timeout=10)
    after=remote(r'powershell -NoProfile -Command "(Get-FileHash D:\AMGX-Lab\hip-build\amgxsh.dll -Algorithm SHA256).Hash"').stdout.decode().strip()
    if before!=after:raise RuntimeError('Read-only AMGX DLL changed during run')
    alive=remote(r'''powershell -NoProfile -Command "@(Get-Process amgx_gpu_daemon -ErrorAction SilentlyContinue).Count"''').stdout.decode().strip()
    if alive!='0':raise RuntimeError('Daemon process remains: '+alive)
    (results/'lifecycle.json').write_text(json.dumps({'dll_sha256_before':before,'dll_sha256_after':after,'daemon_processes_after_shutdown':int(alive),'host_gateway':host},indent=2)+'\n')
    wsl('mkdir -p /mnt/d/AMGX-Lab/openfoam-lab/results; cp /opt/amgx-openfoam-lab/openfoam_3d_cavity_results.json /mnt/d/AMGX-Lab/openfoam-lab/; cp /opt/amgx-openfoam-lab/cases/cpu/icoFoam.log /mnt/d/AMGX-Lab/openfoam-lab/results/cpu_icoFoam.log; cp /opt/amgx-openfoam-lab/cases/gpu/icoFoam.log /mnt/d/AMGX-Lab/openfoam-lab/results/gpu_icoFoam.log; cp /opt/amgx-openfoam-lab/cases/cpu/blockMesh.log /mnt/d/AMGX-Lab/openfoam-lab/results/blockMesh.log')
    for name in ['cpu_icoFoam.log','gpu_icoFoam.log','blockMesh.log']:scp(a.host+':'+LAB+'/results/'+name,str(results/name))
    for name in ['gpu_timings.csv','daemon.stdout.log','daemon.stderr.log']:scp(a.host+':'+LAB+'/'+name,str(results/name))
    scp(a.host+':'+LAB+'/openfoam_3d_cavity_results.json',str(ROOT/'openfoam_3d_cavity_results.json'))
    remote('tasklist /FI "IMAGENAME eq amgx_tests_launcher.exe" /FO CSV','concurrent_amgx_processes.csv')
    wsl('lscpu; dpkg-query -W openfoam libopenfoam; uname -a','environment.log')
    summary=ROOT/'openfoam_3d_cavity_results.json'
    data=json.loads(summary.read_text())
    data['lifecycle']=json.loads((results/'lifecycle.json').read_text())
    data['transport_probe']=json.loads((results/'transport.json').read_text())
    data['environment']['dll_sha256']=before
    data['environment']['timing_isolation']='No exclusive CPU/GPU reservation. Check concurrent_amgx_processes.csv. Other AMGX/Python workloads may overlap; timings are observed integration timings.'
    data['field_artifacts']={'cpu':'/opt/amgx-openfoam-lab/cases/cpu/0.1/{p,U}', 'gpu':'/opt/amgx-openfoam-lab/cases/gpu/0.1/{p,U}', 'note':'Complete ASCII fields retained on amd9070 WSL; every internal cell compared, hashes and samples committed.'}
    summary.write_text(json.dumps(data,indent=2)+'\n')
    # Preserve numerical log content while making committed text UTF-8/LF.
    for artifact in results.iterdir():
        if artifact.suffix not in ('.log','.csv'):
            continue
        raw=artifact.read_bytes()
        if not raw:
            continue
        try: text=raw.decode('utf-8')
        except UnicodeDecodeError: text=raw.decode('gb18030')
        artifact.write_text(text.replace('\r\n','\n').rstrip()+'\n')
    print('Completed 64^3, 20 steps, 40 pressure solves per backend. Daemon stopped; DLL unchanged.')

if __name__=='__main__':main()
