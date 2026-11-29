#!/usr/bin/env python3
"""Sync changed sources (preserving mtimes for unchanged files) and incrementally build on amd9070.
No GPU code is executed by this script.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROCM = r'C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
VENV = r'C:\Strata-Lab\Strata\.venv\Scripts'
MANIFEST_FILE = ROOT / '.remote_sync_manifest.json'

PROBE = '''#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsparse/hipsparse.h>
#include <hipsolver/hipsolver.h>
__global__ void increment(int *p) { ++*p; }
extern "C" __declspec(dllexport) int probe() {
  hipblasHandle_t b; hipsparseHandle_t s; hipsolverHandle_t v;
  hipblasCreate(&b); hipsparseCreate(&s); hipsolverCreate(&v);
  hipblasDestroy(b); hipsparseDestroy(s); hipsolverDestroy(v);
  int *p = nullptr; hipMalloc(&p, sizeof(int));
  increment<<<1,1>>>(p); hipFree(p);
  return 0;
}
'''
CMAKE = '''cmake_minimum_required(VERSION 3.24)
set(CMAKE_NINJA_FORCE_RESPONSE_FILE 1 CACHE INTERNAL "")
project(hip_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
set_source_files_properties(probe.cu PROPERTIES LANGUAGE CXX)
add_library(probe SHARED probe.cu)
target_compile_options(probe PRIVATE -x hip --offload-arch=gfx1201)
target_include_directories(probe PRIVATE "$ENV{ROCM}/include")
target_link_directories(probe PUBLIC "$ENV{ROCM}/lib")
target_link_libraries(probe PUBLIC amdhip64 hipblas hipsparse hipsolver)
add_executable(probe_main main.cpp)
target_link_libraries(probe_main PRIVATE probe)
'''

def run(*args):
    subprocess.run(args, check=True)

def collect_source_files(force_all=False):
    old_manifest = {}
    if not force_all and MANIFEST_FILE.exists():
        try:
            old_manifest = json.loads(MANIFEST_FILE.read_text())
        except Exception:
            old_manifest = {}
    new_manifest = {}
    changed = []
    for name in ('CMakeLists.txt', 'ReleaseVersion.txt', 'include', 'src', 'examples', 'external'):
        p = ROOT / name
        files = [p] if p.is_file() else [x for x in p.rglob('*') if x.is_file()]
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            new_manifest[rel] = h
            if old_manifest.get(rel) != h:
                changed.append((f, 'source/' + rel))
    return changed, new_manifest

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--host', default='amd9070')
    p.add_argument('--remote', default='D:/AMGX-Lab')
    p.add_argument('--probe-only', action='store_true')
    p.add_argument('--skip-probe', action='store_true')
    p.add_argument('--force-sync', action='store_true')
    p.add_argument('--reconfigure', action='store_true')
    p.add_argument('--keep-going', action='store_true')
    p.add_argument('--targets', nargs='+', default=['amgxsh', 'amgx_capi', 'amgx_tests_launcher'])
    p.add_argument('--jobs', type=int, default=12)
    a = p.parse_args()

    changed, new_manifest = ([], {}) if a.probe_only else collect_source_files(a.force_sync)
    with tempfile.TemporaryDirectory() as tmp:
        t = pathlib.Path(tmp)
        base = a.remote.replace('/', '\\')
        lines = [
            '@echo off', 'setlocal',
            'call "D:\\DLSSNR-Lab\\build-tools\\VC\\Auxiliary\\Build\\vcvars64.bat"',
            'if errorlevel 1 exit /b 1',
            f'set "ROCM={ROCM}"',
            f'set "PATH={VENV};{ROCM}\\bin;{ROCM}\\lib\\llvm\\bin;%PATH%"',
            f'cd /d "{base}"',
        ]
        if not a.skip_probe:
            probe = t / 'probe'; probe.mkdir()
            (probe / 'probe.cu').write_text(PROBE)
            (probe / 'main.cpp').write_text('extern "C" __declspec(dllimport) int probe();\nint main() { return probe(); }\n')
            (probe / 'CMakeLists.txt').write_text(CMAKE)
            lines += [
                'cmake -S probe -B probe-build -G Ninja -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DCMAKE_BUILD_TYPE=Release',
                'if errorlevel 1 exit /b 1',
                'cmake --build probe-build',
                'if errorlevel 1 exit /b 1',
            ]
        if not a.probe_only:
            need_cfg = a.reconfigure or a.force_sync or any(arc.endswith('CMakeLists.txt') for _, arc in changed)
            if need_cfg:
                lines += [
                    'cmake -S source -B hip-build -G Ninja -DAMGX_BACKEND=HIP -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="%ROCM%/lib/llvm/bin/clang.exe" -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DAMGX_ROCM_ROOT="%ROCM%"',
                    'if errorlevel 1 exit /b 1',
                ]
            else:
                lines += [
                    'if not exist hip-build\\build.ninja (',
                    '  cmake -S source -B hip-build -G Ninja -DAMGX_BACKEND=HIP -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="%ROCM%/lib/llvm/bin/clang.exe" -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DAMGX_ROCM_ROOT="%ROCM%"',
                    '  if errorlevel 1 exit /b 1',
                    ')',
                ]
            extra_ninja = ' -- -k 0' if a.keep_going else ''
            tgt_str = ' '.join(a.targets)
            lines += [
                f'cmake --build hip-build --parallel {a.jobs} --target {tgt_str}{extra_ninja}',
                'if errorlevel 1 exit /b 1',
            ]
        (t / 'build.cmd').write_bytes(('\r\n'.join(lines) + '\r\n').encode())
        archive = t / 'sync.tar'
        with tarfile.open(archive, 'w') as tar:
            if not a.skip_probe:
                tar.add(t / 'probe', arcname='probe')
            tar.add(t / 'build.cmd', arcname='build.cmd')
            for f, arc in changed:
                tar.add(f, arcname=arc)
        print(f"Syncing {len(changed)} changed files to {a.host}:{a.remote} ...", flush=True)
        run('ssh', a.host, f'cmd /c "if not exist {base} mkdir {base}"')
        run('scp', str(archive), f'{a.host}:{a.remote}/sync.tar')
        # Record only sources that were successfully extracted on the host.
        # A compiler failure still preserves the synced manifest for the next retry.
        run('ssh', a.host, f'cmd /c "cd /d {base} && tar -xf sync.tar"')
        if not a.probe_only:
            MANIFEST_FILE.write_text(json.dumps(new_manifest, indent=2))
        run('ssh', a.host, f'cmd /c "cd /d {base} && build.cmd"')

if __name__ == '__main__':
    main()
