"""Build official pyamgx in place and mount it only in the invoking venv."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import platform
import sysconfig
import subprocess
import sys

p = argparse.ArgumentParser(__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--amgx-root', type=Path, required=True)
p.add_argument('--amgx-build', type=Path, required=True)
p.add_argument('--metadata', type=Path, required=True)
p.add_argument('--force', action='store_true')
a = p.parse_args()
source = a.source.resolve()
setup = source / 'setup.py'
backup = source / 'setup.py.upstream-original'
original = backup.read_text() if backup.exists() else setup.read_text()
if sys.platform == 'win32':
    if not backup.exists(): backup.write_text(original)
    updated = original.replace("extra_compile_args=['-fopenmp']", "extra_compile_args=['/openmp']").replace("extra_link_args=['-lgomp']", "extra_link_args=[]")
    setup.write_text(updated)
    a.metadata.with_suffix('.setup.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True), fromfile='upstream/setup.py', tofile='windows/setup.py')))
env = dict(os.environ, AMGX_DIR=str(a.amgx_root.resolve()), AMGX_BUILD_DIR=str(a.amgx_build.resolve()))
subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'] + (['--force'] if a.force else []), cwd=source, env=env, check=True)
Path(sysconfig.get_paths()['purelib'], 'pyamgx_inplace.pth').write_text(str(source) + '\n')
files = sorted((source / 'pyamgx').glob('*.pyx')) + sorted((source / 'pyamgx').glob('*.pxi'))
metadata = {'python': sys.version, 'platform': platform.platform(), 'source': str(source), 'amgx_root': str(a.amgx_root), 'amgx_build': str(a.amgx_build), 'wrapper_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, 'binding_api_modified': False}
a.metadata.write_text(json.dumps(metadata, indent=2))
print(json.dumps(metadata, indent=2))
