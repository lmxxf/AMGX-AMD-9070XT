# HIP build entry points

Windows: `python3 scripts/remote_build_9070xt.py [--probe-only] [--jobs 8]`.
Default host `amd9070`, directory `D:/AMGX-Lab`. Requires local OpenSSH and
remote Windows tar, MSVC vcvars64, ROCm 10.2 and the Strata Python environment.
Each invocation syncs sources, builds the small HIP DLL/EXE probe, then builds
`amgxsh`, `amgx_capi`, `amgx_tests_launcher` incrementally. Failures propagate.
No executable or GPU kernel is run by this script. Before any manual GPU run,
inspect `ssh amd9070 tasklist` and defer while a large game is active.

Linux: `ROCM_PATH=/opt/rocm scripts/build_hip_linux.sh /tmp/amgx-hip-build`.
Extra arguments after the build directory go to CMake, e.g.
`-DAMGX_HIP_ARCHITECTURES=gfx1100`. Default is gfx1201. Requires hipcc and Ninja.
Linux ROCm was not available on the DGX Spark; this path has not been compiled.

Windows uses ROCm clang.exe/clang++.exe with the MSVC environment and ABI.
Mixing cl.exe for C and GNU-style clang++ for C++ is rejected by CMake 4.4.
HIP enables only C/CXX, marks .cu as CXX with `-x hip`, and uses Ninja response
files for compile and link commands. SDK libraries are found by full path.
Windows defines WIN32/_WINDOWS/NOMINMAX and omits m/pthread/rt/dl.

## Validation on amd9070

`hip_windows_probe.log`: SUCCESS, DLL and EXE linked for gfx1201 with
amdhip64/hipblas/hipsparse/hipsolver; compile and link commands contain @rsp.
The probe includes a real kernel launch and library calls but was not executed.

`hip_windows_build.log`: CMake configure/generate SUCCESS; AMGX source compilation
FAILED. Unmodified headers still contain CUDA types (cudaError_t/cudaStream_t)
and rocThrust 10.2 reports unresolved ::thrust with the requested wrapped
namespace. Full amgxsh.dll/amgx_capi.exe/amgx_tests_launcher.exe are NOT produced.
These are source portability blockers, not a successful full HIP build. Source
changes under include/ and src/ were outside this task's permitted scope.
Re-run the same build after the source-porting changes have been merged.
