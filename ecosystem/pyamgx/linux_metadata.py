"""Audit installed, in-process native binding and read-only AMGX dependency."""
import argparse,hashlib,json,os,pathlib,platform,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--amgx-dir',type=pathlib.Path,required=True);p.add_argument('--source',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
import pyamgx
lib=(a.amgx_dir/'lib/libamgxsh.so').resolve()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def cmd(*args):return subprocess.check_output(args,text=True).strip()
maps=pathlib.Path('/proc/self/maps').read_text()
loaded=sorted({line.split()[-1] for line in maps.splitlines() if 'libamgxsh.so' in line})
if loaded!=[str(lib)]:raise RuntimeError('Unexpected AMGX shared library mapping: '+str(loaded))
revision=cmd('git','-C',str(a.source),'rev-parse','HEAD')
if revision!='6229ff008ee5a264cfc1799eeb2f83d96da0aadc':raise RuntimeError(revision)
subprocess.run(['git','-C',str(a.source),'diff','--exit-code','HEAD','--'],check=True)
result={'python':sys.version,'platform':platform.platform(),'upstream_commit':revision,'shallow_clone':cmd('git','-C',str(a.source),'rev-parse','--is-shallow-repository'),'upstream_tracked_files_modified':False,'binding_path':pyamgx.__file__,'amgx_library':str(lib),'amgx_sha256':digest(lib),'amgx_header_sha256':digest(a.amgx_dir/'include/amgx_c.h'),'loaded_amgx_paths':loaded,'extension_dynamic_section':cmd('readelf','-d',pyamgx.__file__),'loaded_gpu_runtime':sorted({line.split()[-1] for line in maps.splitlines() if 'libamdhip64.so' in line}),'packages':cmd(sys.executable,'-m','pip','freeze').splitlines()}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
