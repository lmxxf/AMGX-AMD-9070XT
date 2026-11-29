#!/usr/bin/env python3
"""Require exact case coverage and no CUDA-PASS/HIP-FAIL; retain upstream failures."""
import json,pathlib,re,gzip
HERE=pathlib.Path(__file__).resolve().parent

def parse(backend):
 path=HERE/'logs'/(backend+'_units.log')
 text=path.read_text(errors='replace') if path.exists() else gzip.open(str(path)+'.gz','rt',errors='replace').read()
 text=text.split('Unit test logs:')[-1]
 matches=list(re.finditer(r'^([\w]+) ([hd][A-Z]+I): (.*)',text,re.M));cases={};histories={}
 for i,m in enumerate(matches):
  key=m[1]+' '+m[2];end=matches[i+1].start() if i+1<len(matches) else len(text)
  detail=text[m.start():end].strip();record={'status':'passed' if '[PASSED]' in m[3] else 'failed','detail':detail}
  histories.setdefault(key,[]).append(record);cases[key]=dict(record)
 summary=json.loads((HERE/(backend+'_unit_summary.json')).read_text())
 total,failed=map(int,summary['upstream_total_failed'].split())
 assert not summary['timed_out'] and len(cases)==total
 assert sum(v['status']=='failed' for v in cases.values())==failed
 for key in cases:cases[key]['attempt_history']=histories[key]
 return {'summary':summary,'cases':cases}

def upstream_reason(key):
 if key.startswith('BlockConversionTest '):return 'Upstream host block conversion compares structural nnz after block densification; fails on CUDA too.'
 if key.startswith('CAPIUpload'):return 'Distributed-upload API is unavailable in this CMAKE_NO_MPI build; fails on CUDA too.'
 if key.startswith(('ExplicitZeroValues ','ImplicitZeroInDiagonal ')):return 'Factory sweep invokes CF_JACOBI without AMG C/F separation metadata; fails on CUDA too.'
 if key.startswith(('GeneratedMatrixDistributedIOTest ','GeneratedMatrixIOTest ')):return 'Upstream generated IO round-trip assertions fail on the original CUDA path too; raw mismatch retained.'
 if key.endswith(' dDFI') and key.startswith(('SmootherBlocksizes ','SmootherCusparse ','SmootherNaNRandom ')):return 'Original CUDA path explicitly throws NOT_IMPLEMENTED for this mixed-precision sparse operation.'
 raise RuntimeError('Unclassified CUDA failure: '+key)

def main():
 cuda=parse('cuda');hip=parse('hip');assert cuda['cases'].keys()==hip['cases'].keys()
 passed=[];skips={};differences={}
 for key,c in cuda['cases'].items():
  h=hip['cases'][key]
  if c['status']!=h['status']:differences[key]={'cuda':c,'hip':h}
  elif c['status']=='passed':passed.append(key)
  else:skips[key]={'reason':upstream_reason(key),'cuda':c,'hip':h}
 result={'registered_instances':len(cuda['cases']),'passed_on_both':passed,'baseline_failures_excluded_from_backend_pass_gate':skips,'backend_differences':differences,'cuda':cuda['summary'],'hip':hip['summary']}
 result['known_empty_loop_instances']=[key for key in passed if key.startswith('LargeMatricesSupport ')]
 result['passed_instances_excluding_known_empty_loops']=len(passed)-len(result['known_empty_loop_instances'])
 result['disabled_upstream_pmis_probe']='classical_pmis.cu has no active upstream registrations; explicitly enabling its three device cases failed on CUDA; patch and raw probe logs retained, no PASS credited.'
 result['successful_after_failed_attempt']={backend:[key for key,case in run['cases'].items() if case['status']=='passed' and any(a['status']=='failed' for a in case['attempt_history'])] for backend,run in [('cuda',cuda),('hip',hip)]}
 (HERE/'unit_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
 print('registered',len(cuda['cases']),'passed on both',len(passed),'shared upstream failures',len(skips),'backend differences',len(differences))
 assert not differences,list(differences)
 assert not any(result['successful_after_failed_attempt'].values()),result['successful_after_failed_attempt']
if __name__=='__main__':main()
