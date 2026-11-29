#!/usr/bin/env python3
"""Sync current sources, validate Windows HIP toolchain, then incrementally build.
No GPU code is executed. --probe-only stops after DLL/EXE link validation.
"""
import argparse
import pathlib
import subprocess
import tempfile
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROCM = r'C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
VENV = r'C:\Strata-Lab\Strata\.venv\Scripts'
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

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--host', default='amd9070')
    p.add_argument('--remote', default='D:/AMGX-Lab')
    p.add_argument('--probe-only', action='store_true')
    p.add_argument('--jobs', type=int, default=8)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        t = pathlib.Path(tmp)
        probe = t / 'probe'; probe.mkdir()
        (probe / 'probe.cu').write_text(PROBE)
        (probe / 'main.cpp').write_text('extern "C" __declspec(dllimport) int probe();\nint main() { return probe(); }\n')
        (probe / 'CMakeLists.txt').write_text(CMAKE)
        base = a.remote.replace('/', '\\')
        lines = ['@echo off', 'setlocal',
                 'call "D:\\DLSSNR-Lab\\build-tools\\VC\\Auxiliary\\Build\\vcvars64.bat"',
                 'if errorlevel 1 exit /b 1', f'set "ROCM={ROCM}"',
                 f'set "PATH={VENV};{ROCM}\\bin;{ROCM}\\lib\\llvm\\bin;%PATH%"',
                 f'cd /d "{base}"',
                 'cmake -S probe -B probe-build -G Ninja -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DCMAKE_BUILD_TYPE=Release',
                 'if errorlevel 1 exit /b 1',
                 'cmake --build probe-build --verbose', 'if errorlevel 1 exit /b 1']
        if not a.probe_only:
            lines += ['cmake -S source -B hip-build -G Ninja -DAMGX_BACKEND=HIP -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="%ROCM%/lib/llvm/bin/clang.exe" -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DAMGX_ROCM_ROOT="%ROCM%"',
                      'if errorlevel 1 exit /b 1',
                      f'cmake --build hip-build --parallel {a.jobs} --target amgxsh amgx_capi amgx_tests_launcher',
                      'if errorlevel 1 exit /b 1']
        (t / 'build.cmd').write_bytes(('\r\n'.join(lines) + '\r\n').encode())
        archive = t / 'sync.tar'
        with tarfile.open(archive, 'w') as tar:
            tar.add(probe, arcname='probe'); tar.add(t / 'build.cmd', arcname='build.cmd')
            if not a.probe_only:
                for name in ('CMakeLists.txt', 'ReleaseVersion.txt', 'include', 'src', 'examples', 'external'):
                    tar.add(ROOT / name, arcname='source/' + name)
        run('ssh', a.host, f'cmd /c "if not exist {base} mkdir {base}"')
        run('scp', str(archive), f'{a.host}:{a.remote}/sync.tar')
        run('ssh', a.host, f'cmd /c "cd /d {base} && tar -xf sync.tar && build.cmd"')

if __name__ == '__main__':
    main()
