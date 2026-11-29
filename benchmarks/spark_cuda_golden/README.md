# DGX Spark CUDA reference

Baseline commit: `58174713ccb6b401e07bd04920d4dd490c244913`. The original
CMake files configured `/tmp/amgx-cuda-build` before any edits. Unmodified
AMGX library sources compiled with CUDA 13.0.88, Release, no MPI, architecture
120 on NVIDIA GB10 (native sm_121). See cuda_configure.log / cuda_build.log.

Reproduce the matrix (<5 MB):

```
python3 benchmarks/spark_cuda_golden/gen_poisson3d_mtx.py /tmp/poisson32.mtx
```

There are 32^3 interior points, 223232 explicitly stored entries, diagonal 6,
neighbor -1, homogeneous Dirichlet boundaries, unit RHS and zero initial guess.
Index x is fastest, then y, then z. No grid-spacing scale factor is applied.

Capture reference logs and solutions (Python 3 + NumPy):

```
python3 benchmarks/spark_cuda_golden/capture_golden.py --build /tmp/amgx-cuda-build
```

JSON files are exact copies of official solver configurations. The capture uses
amgx_capi for official output and the shared library C API for full precision
residual history, downloaded solution hash/norm/samples, and an independently
computed ||Ax-b||2. The C API capture additionally enables main:store_res_history.
History index zero is the initial residual; subsequent entries are completed
iterations. Times are measured observations, not performance guarantees.
Raw solution hashes use little-endian float64 bytes and identify this run only;
use numeric tolerances across GPU backends. Logs have the official printed
iteration history and separate official setup/solve times.

The upstream launcher registers ZERO tests (original_launcher.log). The optional
AMGX_BUILD_CORE_TESTS switch adds four unchanged official test translation units.
The library objects were not rebuilt: four test compilations and one launcher
link. Run `src/amgx_tests_launcher --all --seed 42` from an external build or tmp
directory to avoid writing test framework artifacts into the checkout.
All 14 registered cases passed (core_tests.log), covering six precision/location
modes for vector and norm tests, host config parsing, and device API version.

Three aggregation configurations converged. The official classical PBICGSTAB
and aggressive PMIS FGMRES configurations failed with cudaErrorInvalidDeviceFunction
on this baseline; logs and summary retain those failures. amgx_capi returns zero
even for these failures, so capture checks its output as well as the exit code.
PBICGSTAB_CLASSICAL_AGGRESSIVE_PMIS.json is absent upstream; no such configuration
was silently invented or substituted as a successful result.
