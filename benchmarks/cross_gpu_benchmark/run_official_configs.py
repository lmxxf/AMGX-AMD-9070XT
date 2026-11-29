#!/usr/bin/env python3
"""Run the five unchanged official configurations; inspect output as well as exit code."""
import argparse,importlib.util,json,pathlib,subprocess,sys
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('poisson',ROOT/'benchmarks/spark_cuda_golden/gen_poisson3d_mtx.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from run_benchmark import CONFIGS
p=argparse.ArgumentParser();p.add_argument('--build',default='/tmp/amgx-cuda-utest-build');a=p.parse_args();build=pathlib.Path(a.build)
matrix=HERE/'poisson32.mtx';mod.generate(32,matrix);results={}
for name in CONFIGS:
 r=subprocess.run([str(build/'examples/amgx_capi'),'-m',str(matrix),'-c',str(ROOT/'src/configs'/(name+'.json')),'-mode','dDDI'],capture_output=True,text=True)
 output=r.stdout+r.stderr;(HERE/'logs'/('cuda_official_'+name+'.log')).write_text(output)
 good=r.returncode==0 and 'Total Iterations:' in output and not any(s in output for s in ['***Solver Failed','cudaErrorInvalidDeviceFunction','Thrust failure:'])
 results[name]={'returncode':r.returncode,'passed':good};print(name,results[name],flush=True)
(HERE/'official_cuda_results.json').write_text(json.dumps(results,indent=2)+'\n');matrix.unlink()
if not all(v['passed'] for v in results.values()):raise SystemExit(1)
