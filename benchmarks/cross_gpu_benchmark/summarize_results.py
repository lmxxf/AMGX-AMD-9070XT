#!/usr/bin/env python3
"""Generate the README measurements directly from validated final JSON."""
import json,pathlib
HERE=pathlib.Path(__file__).resolve().parent

def main():
 data=json.loads((HERE/'cross_gpu_results.json').read_text());units=json.loads((HERE/'unit_comparison.json').read_text())
 lines=['## Measured results','',f"Both backends executed {units['registered_instances']} registered instances: {len(units['passed_on_both'])} passed on both and {len(units['baseline_failures_excluded_from_backend_pass_gate'])} shared CUDA-baseline failures were excluded from the backend parity gate. Backend differences: {len(units['backend_differences'])}. The {len(units['known_empty_loop_instances'])} known empty-loop cases are identified in the JSON.",'','Medians of five synchronized setup/solve repetitions after three warmups. CUDA/HIP total above 1 means HIP was faster. Times are milliseconds.','', '| Configuration | Grid | CUDA setup | CUDA solve | HIP setup | HIP solve | CUDA/HIP total | Relative solution L2 difference |','|---|---:|---:|---:|---:|---:|---:|---:|']
 real_res={'cuda':0.,'hip':0.}
 for key,a in data['cuda']['runs'].items():
  b=data['hip']['runs'][key];c=data['comparisons'][key]
  lines.append(f"| {a['case']} | {a['n']}³ | {a['median_setup_ms']:.3f} | {a['median_solve_ms']:.3f} | {b['median_setup_ms']:.3f} | {b['median_solve_ms']:.3f} | {c['cuda_over_hip_total']:.3f} | {c['relative_solution_difference_l2']:.3e} |")
  if a['mode']=='dDDI':
   for backend,r in [('cuda',a),('hip',b)]:real_res[backend]=max(real_res[backend],*(s['true_relative_residual_l2'] for s in r['samples']))
  else:
   complex_key=key
 c=data['comparisons'][complex_key];a=data['cuda']['runs'][complex_key];b=data['hip']['runs'][complex_key]
 lines+=['',f"Maximum measured true relative residual across the 15 real cases: CUDA {real_res['cuda']:.6e}, HIP {real_res['hip']:.6e} (official tolerance 1e-6).",'',f"Complex full-vector relative L2 difference: **{c['relative_solution_difference_l2']:.6e}**, required <1e-11. Relative error to the manufactured exact solution: CUDA {a['relative_error_to_manufactured_solution']:.6e}, HIP {b['relative_error_to_manufactured_solution']:.6e}.",'', 'The complete complex vectors are retained in `complex_solutions.npz` (keys `cuda`, `hip`), allowing an independent full-vector comparison without rerunning GPU solvers. Full raw real vectors are reproducible local artifacts excluded from git.','', 'Canonical results are `cross_gpu_results.json` and `unit_comparison.json`. Files labelled `pre_fix`, `pre_complex`, `validation`, or diagnostic/probe logs retain the investigation history and are not additional final measurements.']
 lines += ['', 'Full-suite counts above use the final framework status. The pre-guard HIP log contains a Dense LU first-attempt process error followed by PASS on retry; see attempt histories and the final zero-byte closure notes. The closing guard patch received compilation validation only.']
 section='\n'.join(lines)+'\n';p=HERE/'README.md';text=p.read_text();marker='<!-- MEASURED_RESULTS -->'
 if marker in text:text=text.split(marker)[0]
 p.write_text(text+'\n'+marker+'\n'+section)
 print(section)
if __name__=='__main__':main()
