"""Aggregate measured results; fail the overall status if official tests are not green."""
import json
import hashlib
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parent

def read(name):return json.loads((ROOT/name).read_text())
def tests(name):
    root=ET.parse(ROOT/name).getroot()
    cases=list(root.iter('testcase'))
    failures=sum(c.find('failure') is not None for c in cases)
    errors=sum(c.find('error') is not None for c in cases)
    skipped=sum(c.find('skipped') is not None for c in cases)
    return {'reported_testcases':len(cases),'passed':len(cases)-failures-errors-skipped,'failures':failures,'errors':errors,'skipped':skipped,'failed_cases':[c.get('classname','')+'::'+c.get('name','') for c in cases if c.find('failure') is not None or c.find('error') is not None]}

hip=read('hip_heat80_shared.json');cuda=read('cuda_heat80_aggregation.json')
with np.load(ROOT/'heat80_system.npz') as p:
    A=sparse.csr_matrix((p['data'],p['indices'],p['indptr']),shape=(512000,512000));b=p['b']
solutions={name:np.load(ROOT/file) for name,file in {
    'windows_cpu':'hip_heat80_shared.cpu.npy','amd_gpu':'hip_heat80_shared.gpu.npy',
    'spark_cpu':'cuda_heat80_aggregation.cpu.npy','cuda_gpu':'cuda_heat80_aggregation.gpu.npy'}.items()}
residuals={name:float(np.linalg.norm(A@x-b)/np.linalg.norm(b)) for name,x in solutions.items()}
comparison={'same_matrix_and_rhs_sha256':hip['system_sha256']==cuda['system_sha256'],'system_sha256':hip['system_sha256'],'independently_recomputed_true_residuals':residuals,'hip_vs_cuda_gpu_relative_l2':float(np.linalg.norm(solutions['amd_gpu']-solutions['cuda_gpu'])/np.linalg.norm(solutions['cuda_gpu'])),'windows_vs_spark_cpu_relative_l2':float(np.linalg.norm(solutions['windows_cpu']-solutions['spark_cpu'])/np.linalg.norm(solutions['spark_cpu']))}
win=read('windows_build_metadata.json');nv=read('cuda_build_metadata.json')
revision=read('upstream_revision.json')['commit']
expected={name:hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT/'upstream'),'show',revision+':pyamgx/'+name])).hexdigest() for name in nv['wrapper_sha256']}
comparison['identical_unmodified_binding_sources']=win['wrapper_sha256']==nv['wrapper_sha256']==expected
old_hashes={item['Path']:item['Hash'].lower() for item in read('remote_amgx_sha256.json')}
audit=read('windows_source_audit.json')
comparison['read_only_amgx_artifacts_unchanged_during_validation']=all(old_hashes[path]==item['sha256'] for path,item in audit['amgx_files'].items())
result={'hardware':{'windows_gpu':read('windows_gpu_hardware.json'),'windows_cpu':read('windows_cpu_hardware.json'),'cuda_gpu':(ROOT/'cuda_gpu_hardware.csv').read_text()},'upstream':read('upstream_revision.json'),'overall_requirement_met':False,'status':'PDE and in-place bindings validated; Windows official suite is NOT green','builds':{'windows':win,'cuda':nv},'official_tests':{'windows_unmodified':tests('windows_official_tests.xml'),'windows_platform_compat':tests('official_tests_compat.xml'),'cuda_unmodified':tests('cuda_official_tests.xml'),'cuda_cupy_namespace_compat':tests('cuda_official_tests_compat.xml')},'pde':{'windows_cpu_and_amd_gpu':hip,'spark_cpu_and_cuda_gpu':cuda,'comparison':comparison},'compatibility_adjustments':{'windows_build':'setup.py OpenMP flags only: -fopenmp -> /openmp; remove -lgomp','pytest':'7.4.4 retains legacy nose-style setup/teardown support','windows_harness':'NamedTemporaryFile(delete_on_close=False), preserving normal cleanup','cuda_harness':'real cupy.sparse alias to real cupyx.scipy.sparse for upstream legacy tests','amgx_c_api_or_structures_modified':False,'cupy_replacement_or_mocks':False},'remaining_blockers':[{'issue':'No native Windows ROCm CuPy distribution found','effect':'test_matrix.py and test_vector.py cannot collect (22 tests unavailable)','evidence':'logs/windows_official_tests.log; https://pypi.amd.com/simple/amd-cupy/; https://pypi.org/pypi/cupy-rocm-7-0/json'},{'issue':'Existing read-only AMGX DLL rejects zero-byte temporary allocation during default 3x3 identity setup','effect':'solver test failures and subsequent lifecycle cascade','location':'src/global_thread_handle.cu:125','evidence':'logs/windows_default_solver_diagnostic.log'},{'issue':'Existing CUDA library classical-AMG setup dispatches an invalid device function on GB10','effect':'optional CUDA comparison uses explicit aggregation AMG; GPU timings are not a same-algorithm hardware comparison','evidence':'logs/cuda_heat80.log'}],'timing_caveats':['CPU reference uses one thread for BLAS/OpenMP; CG+Jacobi vs AMG-FGMRES compares algorithms as well as devices.','GPU speedup excludes setup/upload/warmup; their durations are recorded separately.','HIP uses classical AMG and CUDA uses aggregation AMG. Do not attribute their timing ratio to hardware alone.']}
assert comparison['same_matrix_and_rhs_sha256'] and comparison['identical_unmodified_binding_sources'] and comparison['read_only_amgx_artifacts_unchanged_during_validation']
assert max(residuals.values())<2e-8
assert comparison['hip_vs_cuda_gpu_relative_l2']<1e-6
(ROOT/'pyamgx_validation_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'overall_requirement_met':False,'tests':result['official_tests'],'comparison':comparison,'amd_gpu':hip['gpu'],'windows_cpu':hip['cpu']},indent=2))
