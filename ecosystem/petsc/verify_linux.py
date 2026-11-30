"""Read-only audit of the installed PETSc/AMGX bridge and scratch cleanup."""
import hashlib,json,os,re,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
meta=json.loads((root/'petsc_amgx_install.json').read_text())
prefix=Path(meta['prefix']);source=Path(meta['source'])
conf=(prefix/'include/petscconf.h').read_text()
amgx=Path(os.environ.get('AMGX_DIR',str(Path.home()/'work/AMGX-AMD-9070XT/build-hip/install')))/'lib/libamgxsh.so'
linked=subprocess.check_output(['ldd',str(prefix/'lib/libpetsc.so')],text=True)
def enabled(macro):return bool(re.search(r'^#define '+macro+r' 1$',conf,re.M))
report={'petsc_have_amgx':enabled('PETSC_HAVE_AMGX'),'petsc_have_amgx_hip':enabled('PETSC_HAVE_AMGX_HIP'),'petsc_have_cuda':enabled('PETSC_HAVE_CUDA'),'petsc_have_full_hip_backend':enabled('PETSC_HAVE_HIP'),'nvcc_in_path':shutil.which('nvcc'),'cuda_install_directory_exists':Path('/usr/local/cuda').exists(),'mpi':not enabled('PETSC_HAVE_MPIUNI'),'mpi_library_linked':bool(re.search(r'libmpi(?:ch)?\.so',linked)),'amgx_sha256':hashlib.file_digest(amgx.open('rb'),'sha256').hexdigest(),'amgx_unchanged':False,'build_tree_removed':not (source/'arch-rocm-amgx').exists(),'link_dependencies':linked.splitlines(),'installed_library_bytes':(prefix/'lib/libpetsc.so').stat().st_size}
report['amgx_unchanged']=report['amgx_sha256']==meta['amgx_sha256_before_and_after']
assert report['petsc_have_amgx'] and report['petsc_have_amgx_hip'] and report['mpi'] and report['mpi_library_linked']
assert not report['petsc_have_cuda'] and report['nvcc_in_path'] is None
assert report['amgx_unchanged'] and report['build_tree_removed']
assert 'libamgxsh.so' in linked and 'libamdhip64.so' in linked
assert not re.search(r'lib(?:cuda|cudart)\.so',linked)
(root/'petsc_install_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
