"""Run unmodified upstream tests, preserving pytest's real exit code."""
import argparse
from pathlib import Path
import sys
from runtime_env import activate
activate()
import pytest
p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--junit', type=Path, required=True)
p.add_argument('--cupy-legacy-sparse', action='store_true')
p.add_argument('--windows-tempfiles', action='store_true')
a, extra = p.parse_known_args()
if a.windows_tempfiles:
    import tempfile
    original_tempfile = tempfile.NamedTemporaryFile
    def shareable_tempfile(*args, **kwargs):
        kwargs.setdefault('delete_on_close', False)
        return original_tempfile(*args, **kwargs)
    tempfile.NamedTemporaryFile = shareable_tempfile
    print('Platform compatibility: NamedTemporaryFile(delete_on_close=False), Python 3.12 Windows', flush=True)
if a.cupy_legacy_sparse:
    import cupy
    import cupyx.scipy.sparse
    print('Dependency compatibility: CuPy.sparse = cupyx.scipy.sparse (real GPU implementation)', flush=True)
    cupy.sparse = cupyx.scipy.sparse
sys.exit(pytest.main([str(a.source / 'tests'), '-vv', '-ra', '--junitxml=' + str(a.junit), *extra]))
