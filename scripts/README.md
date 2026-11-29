# HIP build entry points

Windows: `python3 scripts/remote_build_9070xt.py [--skip-probe] [--jobs 12]`.
Default host `amd9070`, directory `D:/AMGX-Lab`. Requires local OpenSSH and
remote Windows tar, MSVC vcvars64, ROCm 10.2 and the Strata Python environment.
Each invocation syncs changed sources, optionally builds the HIP DLL/EXE probe, then builds
`amgxsh`, `amgx_capi`, `amgx_tests_launcher` incrementally. Failures propagate.
Use `--reconfigure` after library/configuration changes, `--keep-going` to collect
all Ninja failures, and `--targets` to compile selected targets. The local sync
manifest is updated after successful extraction, even if compilation then fails.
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

2026-11-30: full compile and link succeeded on Windows 11 / ROCm 10.2 / gfx1201:

```sh
python3 scripts/remote_build_9070xt.py --reconfigure --skip-probe --keep-going --jobs 12
```

Artifacts:

- `D:/AMGX-Lab/hip-build/amgxsh.dll`
- `D:/AMGX-Lab/hip-build/examples/amgx_capi.exe`
- `D:/AMGX-Lab/hip-build/src/amgx_tests_launcher.exe`

All three targets returned build exit code 0. No remote GPU executable was run.
The earlier `hip_windows_probe.log` and `hip_windows_build.log` capture historical
probe success and initial portability failures, respectively.

DGX Spark CUDA regression: the same targets built in `/tmp/amgx-cuda-build`
from the main checkout, including the configured official core test sources.
A subsequent incremental build reported `ninja: no work to do.`

`test_hip_complex.cpp` is a standalone host-only regression using the HIP SDK
headers, without linking or initializing GPU libraries. It checks POD ABI,
absence of implicit HIP vector conversions, float/double complex arithmetic
against `std::complex`, and scaled extreme values (6561 input combinations).
For example, from the repository root:

```sh
c++ -std=c++17 -DAMGX_USE_HIP=1 -Iinclude -I"$ROCM_PATH/include" scripts/test_hip_complex.cpp -o /tmp/test_hip_complex
/tmp/test_hip_complex
```
