"""Hash upstream binding/test sources and read-only AMGX artifacts; no GPU work."""
import hashlib
import json
from pathlib import Path
root=Path(__file__).resolve().parent
source=root/'pyamgx-src'
result={'upstream_files':{str(p.relative_to(source)).replace('\\','/'):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in sorted(source.rglob('*')) if p.is_file() and p.suffix in ['.pyx','.pxi'] or p.is_file() and p.parent==source/'tests' and p.suffix=='.py'},'amgx_files':{str(p):{'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in [Path(r'D:\AMGX-Lab\hip-build\amgxsh.dll'),Path(r'D:\AMGX-Lab\hip-build\amgxsh.lib')]}}
(root/'windows_source_audit.json').write_text(json.dumps(result,indent=2))
