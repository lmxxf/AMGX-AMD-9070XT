#!/usr/bin/env python3
"""Run native Linux icoFoam twice and validate process identity, reuse and full fields."""
import argparse,csv,hashlib,json,os,pathlib,re,shutil,subprocess,time
import numpy as np
from compare_fields import compare

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def snapshot(root):
    return {str(f.relative_to(root)):digest(f) for f in sorted(root.rglob('*')) if f.is_file()}

def stats(values):
    a=np.asarray(values,dtype=float)
    if not len(a) or not np.isfinite(a).all():raise ValueError('Empty or nonfinite timings')
    return {'count':len(a),'sum':float(a.sum()),'min':float(a.min()),'median':float(np.median(a)),
        'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max())}

def trace(path,expected,pid):
    with path.open() as f:rows=list(csv.DictReader(f))
    if len(rows)!=expected:raise ValueError(f'{path}: {len(rows)} pressure calls, expected {expected}')
    for index,row in enumerate(rows,1):
        if int(row['call'])!=index or int(row['pid'])!=pid:raise ValueError('Trace is not from this icoFoam process')
        if not np.isfinite(float(row['final_residual'])) or float(row['final_residual'])>1e-7:raise ValueError('Pressure tolerance not met')
        if float(row['solve_ms'])<0 or float(row['total_ms'])<0:raise ValueError('Negative timing')
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True)
    p.add_argument('--n',type=int,default=64);p.add_argument('--steps',type=int,default=20);a=p.parse_args()
    if a.n<2 or a.steps<2:p.error('Use n>=2 and steps>=2')
    root=a.root.resolve();work=a.work.resolve();results=root/'results';results.mkdir(exist_ok=True)
    install=pathlib.Path(os.environ['AMGX_DIR']).resolve();before=snapshot(install)
    plugin=pathlib.Path(os.environ['AMGX_FOAM_LIBBIN'])/'libamgxFoamSolver.so'
    n=a.n**3;expected=2*a.steps;end=a.steps*.005
    result={'case':{'cells':[a.n]*3,'n_cells':n,'pressure_nnz':7*n-6*a.n*a.n,'nu':.01,'Re':100,
        'lid_velocity':[1,0,0],'deltaT':.005,'steps':a.steps,'endTime':end,'PISO_correctors':2,
        'pressure_tolerance':1e-7,'pressure_relTol':0,'velocity_tolerance':1e-8},'runs':{},'fields':{}}
    for backend in ['cpu','gpu']:
        case=work/'cases'/backend
        if case.exists():
            if not (case/'.amgx-openfoam-case').is_file():raise RuntimeError('Refusing to overwrite an unmarked case: '+str(case))
            shutil.rmtree(case)
        shutil.copytree(root/'case',case);(case/'.amgx-openfoam-case').write_text('Generated demo case\n')
        mesh=case/'system/blockMeshDict';mesh.write_text(mesh.read_text().replace('(64 64 64)',f'({a.n} {a.n} {a.n})'))
        control=case/'system/controlDict';control.write_text(control.read_text().replace('endTime 0.1;',f'endTime {end:.10g};').replace('writeInterval 20;',f'writeInterval {a.steps};')+'\nlibs ("libamgxFoamSolver.so");\n')
        controls=case/'system/fvSolution';controls.write_text(controls.read_text().replace('solver GAMG;','solver timedGAMG;' if backend=='cpu' else 'solver AMGX;'))
        env=os.environ.copy();env['PWD']=str(case)
        with (results/(backend+'_blockMesh.log')).open('w') as log:
            subprocess.run(['blockMesh','-case',str(case)],cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        env['AMGX_FOAM_TIMINGS']=str(case/'pressure_timings.csv');env['FOAM_CPU_TIMINGS']=str(case/'pressure_timings.csv')
        env['AMGX_FOAM_LIFECYCLE']=str(case/'amgx_lifecycle.json')
        begin=time.perf_counter()
        with (results/(backend+'_icoFoam.log')).open('w') as log:
            process=subprocess.Popen(['icoFoam','-case',str(case)],cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT)
            code=process.wait()
        elapsed=time.perf_counter()-begin
        if code:raise RuntimeError(f'{backend} icoFoam returned {code}; see {results/(backend+"_icoFoam.log")}')
        log=(results/(backend+'_icoFoam.log')).read_text()
        if len(re.findall(r'^Time = ',log,re.M))!=a.steps:raise ValueError('Unexpected number of time steps')
        solves=re.findall(r'(?:GAMG|AMGX):\s+Solving for p, Initial residual = ([\deE.+-]+), Final residual = ([\deE.+-]+), No Iterations (\d+)',log)
        if len(solves)!=expected:raise ValueError(f'{backend}: expected {expected} pressure solves, got {len(solves)}')
        rows=trace(case/'pressure_timings.csv',expected,process.pid)
        if any(int(row['n'])!=n for row in rows):raise ValueError('Pressure row count mismatch')
        shutil.copy2(case/'pressure_timings.csv',results/(backend+'_pressure_timings.csv'))
        run={'icoFoam_pid':process.pid,'icoFoam_wall_seconds':elapsed,'pressure_calls':expected,
            'pressure_setup_ms':stats([r['setup_ms'] for r in rows]),'pressure_solve_ms':stats([r['solve_ms'] for r in rows]),
            'pressure_total_ms':stats([r['total_ms'] for r in rows]),
            'pressure_solve_ms_excluding_first':stats([r['solve_ms'] for r in rows[1:]]),
            'pressure_solves':[{key:(value if key=='action' else int(value) if key in {'call','pid','n','nnz','iterations','status'} else float(value)) for key,value in row.items()} for row in rows],
            'final_continuity':re.findall(r'^time step continuity errors.*',log,re.M)[-1]}
        if backend=='gpu':
            if any(int(r['status'])!=0 or int(r['nnz'])!=7*n-6*a.n*a.n for r in rows):raise ValueError('AMGX status/nnz mismatch')
            actions={key:sum(r['action']==key for r in rows) for key in ['setup','resetup','rhs_only']}
            if actions!={'setup':1,'resetup':a.steps-1,'rhs_only':a.steps}:raise ValueError('Unexpected matrix reuse: '+str(actions))
            if any(row['action']!='rhs_only' for row in rows[1::2]):raise ValueError('Second PISO correction rebuilt hierarchy')
            life=json.loads((case/'amgx_lifecycle.json').read_text())
            if life['pid']!=process.pid or life['initializations']!=1 or life['resource_creations']!=1 or life['finalizations']!=1 or life['solve_calls']!=expected or life['cleanup_errors']!=0:raise ValueError('Invalid AMGX lifecycle')
            if pathlib.Path(life['library']).resolve()!=(install/'lib/libamgxsh.so').resolve():raise ValueError('Wrong AMGX library loaded')
            run['matrix_actions']=actions;run['lifecycle']=life
            run['pressure_setup_resetup_ms_when_called']=stats([r['setup_ms'] for r in rows if r['action']!='rhs_only'])
            for stage in ['csr','upload','download','verify']:
                run['pressure_'+stage+'_ms']=stats([r[stage+'_ms'] for r in rows])
            shutil.copy2(case/'amgx_lifecycle.json',results/'amgx_lifecycle.json')
        elif (case/'amgx_lifecycle.json').exists():raise ValueError('CPU GAMG unexpectedly initialized AMGX')
        result['runs'][backend]=run
        print(backend,elapsed,'seconds,',expected,'pressure solves',flush=True)
    for name,components in [('U',3),('p',1)]:
        result['fields'][name]=compare(work/'cases/cpu'/f'{end:.6g}'/name,work/'cases/gpu'/f'{end:.6g}'/name,components,n)
    after=snapshot(install)
    if before!=after:raise RuntimeError('Read-only AMGX installation changed')
    result['environment']={'platform':'native Linux shared-library integration','OpenFOAM':subprocess.check_output(['dpkg-query','-W','-f=${Version}','openfoam'],text=True),
        'uname':subprocess.check_output(['uname','-a'],text=True).strip(),'amgx_dir':str(install),'amgx_installation_unchanged':True,
        'amgx_installation_manifest':after,'plugin_sha256':digest(plugin),'cpu_solver':'native distribution GAMG via timing-only timedGAMG delegate',
        'gpu_solver':'in-process AMGX PCG + aggregation AMG + BLOCK_JACOBI','timing':'synchronized API wall time; total includes conversion, upload, setup/resetup, solve, download and true-residual check; first solve retained',
        'field_artifacts':str(work/'cases/{cpu,gpu}'/f'{end:.6g}'/'{U,p}')}
    result['timing']={'cpu_over_gpu_icoFoam_wall_ratio':result['runs']['cpu']['icoFoam_wall_seconds']/result['runs']['gpu']['icoFoam_wall_seconds']}
    target=root/'openfoam_3d_cavity_results.json';target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'fields':result['fields'],'matrix_actions':result['runs']['gpu']['matrix_actions'],'wall_time_ratio':result['timing']},indent=2))
if __name__=='__main__':main()
