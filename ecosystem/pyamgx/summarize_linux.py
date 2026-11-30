"""Validate real run artifacts and compare with the retained Windows reference."""
import hashlib,json,pathlib,xml.etree.ElementTree as ET
HERE=pathlib.Path(__file__).resolve().parent
install=json.loads((HERE/'results/linux_install.json').read_text())
linux=json.loads((HERE/'results/linux_heat80.json').read_text())
windows=json.loads((HERE/'legacy/hip_heat80_shared.json').read_text())
xml=ET.parse(HERE/'results/linux_official_tests.xml')
cases=xml.findall('.//testcase')
counts={'passed':sum(c.find('failure') is None and c.find('error') is None and c.find('skipped') is None for c in cases),'failures':len(xml.findall('.//failure')),'errors':len(xml.findall('.//error')),'skipped':len(xml.findall('.//skipped'))}
if counts!={'passed':18,'failures':0,'errors':0,'skipped':0}:raise RuntimeError('Unexpected official test result: '+str(counts))
if not linux['validated'] or linux['dof']!=512000:raise RuntimeError('Heat validation failed')
if linux['system_sha256']!=windows['system_sha256'] or linux['amgx_config']!=windows['amgx_config']:raise RuntimeError('Windows/Linux systems or AMG configs differ')
lib=pathlib.Path(install['amgx_library']);after=hashlib.sha256(lib.read_bytes()).hexdigest()
if after!=install['amgx_sha256']:raise RuntimeError('Read-only AMGX library changed')
result={'platform':'WSL2 Ubuntu 24.04, native Linux ROCm 10.2, RX 9070 XT','connection':'Python process -> compiled Cython extension -> libamgxsh.so -> HIP; no daemon, socket, or Windows DLL','upstream_commit':install['upstream_commit'],'upstream_modified':False,'tests':counts,'amgx_library':str(lib),'amgx_sha256_before':install['amgx_sha256'],'amgx_sha256_after':after,'gpu_sync_runtime':linux['gpu_sync_runtime'],'linux':linux,'windows_reference':{'path':'legacy/hip_heat80_shared.json','cpu':windows['cpu'],'gpu':windows['gpu'],'system_sha256':windows['system_sha256']},'linux_vs_windows':{'setup_speedup':windows['gpu']['setup_seconds']/linux['gpu']['setup_seconds'],'steady_solve_speedup':windows['gpu']['median_seconds']/linux['gpu']['median_seconds'],'setup_reduction_percent':100*(1-linux['gpu']['setup_seconds']/windows['gpu']['setup_seconds']),'steady_solve_reduction_percent':100*(1-linux['gpu']['median_seconds']/windows['gpu']['median_seconds'])},'measurement_limits':['Historical Windows run vs current Linux run, not simultaneous controlled A/B. Library builds and host load may differ; cannot attribute all differences solely to WDDM.','CPU CG uses one thread; GPU steady median excludes upload/setup and one warmup.','No CuPy installed. Two entire official CuPy-dependent files explicitly excluded; all 18 remaining tests unmodified.']}
(HERE/'linux_rocm_pyamgx_results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'tests':counts,'linux_cpu':linux['cpu'],'linux_gpu':linux['gpu'],'linux_vs_windows':result['linux_vs_windows']},indent=2))
