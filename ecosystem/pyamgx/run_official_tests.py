"""Run unmodified upstream tests and preserve pytest's exit status.

The Linux shell entry explicitly excludes the two CuPy-dependent files.
pytest 7.4.4 preserves the upstream nose-style setup/teardown lifecycle.
"""
import argparse
from pathlib import Path
import sys
import pytest
p=argparse.ArgumentParser(__doc__)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--junit',type=Path,required=True)
a,extra=p.parse_known_args()
sys.exit(pytest.main([str(a.source/'tests'),'-vv','-ra','--junitxml='+str(a.junit),*extra]))
