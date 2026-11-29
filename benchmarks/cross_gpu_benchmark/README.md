# Cross GPU AMGX validation

All scripts and results in this directory belong to the isolated
`drone-utest-benchmark` worktree. The AMD source/build trees are exclusively
`D:/AMGX-Lab/utest-lab/source` and `D:/AMGX-Lab/utest-lab/hip-build`.
The sibling `D:/AMGX-Lab/source` and `D:/AMGX-Lab/hip-build` are not changed.

## Reproduction

```sh
cmake -S . -B /tmp/amgx-cuda-utest-build -G Ninja \
  -DAMGX_BACKEND=CUDA -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CUDA_ARCHITECTURES=120;121' -DAMGX_BUILD_SELF_CONTAINED_TESTS=ON
cmake --build /tmp/amgx-cuda-utest-build --parallel 12 \
  --target amgxsh amgx_capi amgx_tests_launcher
python3 benchmarks/cross_gpu_benchmark/remote_lab.py build
python3 benchmarks/cross_gpu_benchmark/run_official_configs.py
python3 benchmarks/cross_gpu_benchmark/run_units.py --backend cuda \
  --launcher /tmp/amgx-cuda-utest-build/src/amgx_tests_launcher
python3 benchmarks/cross_gpu_benchmark/run_benchmark.py --backend cuda \
  --library /tmp/amgx-cuda-utest-build/libamgxsh.so \
  --output benchmarks/cross_gpu_benchmark/cuda_results.json --complex
```

Remote invocations use `remote_lab.py run --command ...`. It runs the required
`tasklist /FI "MEMUSAGE gt 1000000"` check before starting a GPU program and
sets the ROCm bin and isolated build directories in PATH using `cmd /v:on`.
The remote Python interpreter is `C:/Strata-Lab/Strata/.venv/Scripts/python.exe`.
Copy current benchmark scripts to `utest-lab/benchmark` before running them;
pass `--source D:/AMGX-Lab/utest-lab/source` to the remote benchmark driver.

## Test selection and failure accounting

`test_inventory.json` audits all 60 upstream test translation units. Forty-eight
self-generated test translation units are compiled; 47 register active cases.
`classical_pmis.cu` has all registrations commented out upstream. Its three
explicit GPU probe registrations failed on CUDA too (two conflicting rows),
so that inactive test is retained as an upstream exclusion with its probe patch
and logs, and is not counted as a PASS. The PMIS algorithm is exercised by both
Classical benchmark configurations at all three sizes. Twelve files require the
unavailable external Public/Internal test matrices and are not registered by
`AMGX_BUILD_SELF_CONTAINED_TESTS`. File-reading helpers in the CSR tests do not
make their registered, generated-Poisson cases dependent on external data.
Generated IO tests use temporary files in the experiment work directory.

The upstream `LargeMatricesSupport` loop has the condition `bsize=1; bsize<1`.
It supplies no active numerical coverage; a registered PASS is not credited as
a large-matrix result. Actual large-matrix coverage comes from the benchmarks.

The test framework retries failing cases in a new worker. Raw logs retain both
attempts. The framework exit-code fix uses the portable retry sentinel 77,
decodes POSIX wait status, and records all other nonzero worker exits including
Windows access violations, so a crash cannot silently stall progress accounting.

## Measurement contract

For each of the five official configurations and each size 32³, 64³, 100³:

* CSR double values, signed 32-bit indices, scalar blocks, `dDDI` mode.
* Diagonal 6, six neighbor coefficients -1, homogeneous Dirichlet boundaries,
  unit RHS, zero initial solution; x coordinate varies fastest.
* Respectively 32,768 / 262,144 / 1,000,000 rows and
  223,232 / 1,810,432 / 6,940,000 explicitly stored nonzeros.
* Three warmups followed by five measured repetitions in the same process.
  Each repetition creates a fresh matrix and solver to prevent cached coloring,
  reordering, or hierarchy reuse from removing setup work.
* Explicit device synchronization at timing boundaries. Host generation,
  uploads, handle creation/destruction, vector download and residual checking
  are outside the setup/solve timing. JSON stores all samples and separate
  setup, solve and combined medians in milliseconds.
* Official solver parameters and tolerance are preserved; printing/timing output
  is disabled and residual history storage enabled. Exact effective configs and
  matrix/RHS hashes are recorded. CPU BLAS uses one thread for residual checks.

The complex case is 32³, mode `dZZI`, double complex values, with stencil
`[-1,-1,-1.25,5+0.5i,-0.75,-1,-1]`. It is non-Hermitian and has an indefinite
Hermitian part. It represents a shifted Helmholtz operator plus directional
advection. RHS is computed from the manufactured solution
`((j % 97)-48)/64 + i*((7*j % 89)-44)/64` (binary-exact rational
values and stencil coefficients give identical RHS bytes on ARM and x86). The upstream complex factory registers GMRES (FGMRES is real-only). Complex
GMRES has no preconditioner, restart 100,
maximum 1000 iterations, absolute solver tolerance 1e-11 and an independent
true-relative-residual verification limit of 2e-13. The stock RELATIVE_INI
criterion has a hard-coded 1e-12 relative floor, so ABSOLUTE is used for this
higher-precision complex validation; the five real configs remain unchanged.
The last measured full downloaded solution vectors are compared, requiring relative L2 difference
below 1e-11 across devices; hashes alone are not a numeric comparison.
All repetitions have independent true-residual checks. Raw real vectors are
reproducible local artifacts ignored by git; the final complex vectors are
retained as a compact compressed artifact. All measured
samples, true residuals, manufactured-solution errors and cross-device comparison
results belong in `cross_gpu_results.json`.

## Diagnostic references

Adding sm_121 is necessary for native GB10 code coverage, but the architecture-only
build still reproduced the Classical launch failure. Its logs and sanitizer
backtrace are retained. The failing host stack identifies CUB `DeviceFor::Bulk`
inside CSR multiplication's sequence fill, not a missing Classical sm_121 cubin.
Changing the CUDA 13 host-stub linkage switch did not fix this failure and was
reverted. The final CUDA-13-only `thrust_wrapper::sequence` implementation uses a
checked grid-stride fill kernel, preserving empty ranges and nonzero starts.
The unchanged five official configurations then passed 5/5 on GB10. The
compatibility regression probe covers lengths 0, 1, 255, 256, 257 and 1025.
NVIDIA documents the related compiler linkage changes in
[global-template host-stub linkage](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-compiler-driver-nvcc/index.html#static-global-template-stub-true-false-static-global-template-stub);
the AMGX failure and remedy above are established by the captured runtime probes.

The scalar Gauss-Seidel warp/subwarp paths omitted the external diagonal term
from `b-A*x`, leading to divergent updates when the diagonal is outside CSR.
The correction subtracts that term before dividing by the diagonal. The norm
unit test reference now accumulates in wider precision instead of a serial float
sum; its assertion tolerance is unchanged. The C API failure test used the integer
`A.diag` offset array as floating point diagonal values; it now passes external
diagonal values only when the matrix actually has the DIAG property. The CUDA
regression for these three areas passes all nine registered instances.

The CSR row-length transform-reduce functor previously read `&argument + 1`.
This assumes the reduction passes an element by reference from its original
array, which is not guaranteed. It now transforms counting iterators and reads
both offsets explicitly from the CSR offset array. The CUDA LowDeg determinism
regression passes all three precision modes after this fix.

The complex CUDA path also exposed three upstream algebra errors: device `dotc`
used unconjugated BLAS `dotu`, GMRES projected Arnoldi vectors in reversed
inner-product order, and its complex plane rotations discarded phase. Both
backends use the corrected Hermitian product and unitary rotation. The rotation
probe checks annihilation/unitarity for 1004 random/edge cases; the independent
manufactured solution validates the full iteration rather than only reported
convergence. Logs retain the original missing-FGMRES-factory and GMRES failures.
These fixes apply equally to the CUDA reference and HIP implementation; the
unmodified complex solver is not represented as a successful reference.

On Windows the system and SDK HIP runtime DLLs have identical version strings
but different file hashes. The benchmark synchronizes the exact module handle
already imported by AMGX, rather than loading a second HIP runtime by path.
The loaded runtime path and SHA256 are recorded with each final result file.

## Unit-test result accounting

The full launcher runs 166 registered instances on each backend. Final counts
are recorded in `unit_comparison.json`, with all per-instance statuses and no
CUDA-PASS/HIP-FAIL differences. Raw launcher exit codes remain nonzero for the
preserved CUDA-baseline failures; the backend parity gate is `compare_units.py`.
The three empty-loop `LargeMatricesSupport` instances are identified separately.

Shared CUDA-baseline failures are retained rather than changed into passing stubs:

| Instances | Upstream issue / unavailable feature |
|---:|---|
| 3 | Host block conversion round-trip structural-nnz assertion |
| 5 | Distributed-upload API unavailable with CMAKE_NO_MPI |
| 6 | CF_JACOBI requires AMG C/F metadata, absent in standalone zero-value factory sweeps |
| 6 | Generated IO round-trip assertions (matrix/RHS/initial solution) |
| 3 | dDFI sparse smoother path explicitly NOT_IMPLEMENTED in original CUDA |

`test_inventory.json` lists every excluded external-fixture source. In particular,
energymin, eigensolver, external matrix-coloring and ILU/DILU equivalence tests
are not claimed as self-contained passes. Logs are committed as lossless gzip
files; scripts accept the raw files produced by a fresh run as well.

The official configs retain their original determinism settings. Fresh hierarchy
construction can change the iteration count (for example 14 or 15 for the large
HIP W-cycle); all per-repetition iteration counts and residuals remain in JSON.
The reported timing is the time of the actual converged solve.



## Final zero-byte allocation closure

The final memory-wrapper patch returns `NULL` and success for zero-byte host or
device allocation, and returns success immediately for freeing `NULL`. These
checks precede memory-manager access and the native async allocation path, so
small pyamgx buffers cannot reach `MemoryPool::allocate(0)` and its line-125
FatalError. CUDA and HIP final builds validate this patch; no additional runtime
tests were run after it, as requested in the closing instruction.

The recorded full-suite counts are final statuses after the upstream framework's
retry policy. The HIP pre-guard history includes one first-attempt process error
in `DenseLUSolverTest_Factorization_Id_32 dDDI`, followed by a successful retry.
It is retained explicitly in `successful_after_failed_attempt` and the per-case
attempt histories. A 400-execution standalone Dense LU stress run did not
reproduce that failure. The SDK query confirmed zero workspace for sizes 2 and
32, whereas size 256 requires nonzero workspace; the memory pool rejects zero
requests without the final guard. A causal stack trace for the historical
process error was unavailable, so it is not presented as a clean first-attempt
PASS or as a post-patch runtime verification.

The native Windows launcher now stages the exact SDK HIP runtime beside its
executable. The loaded parent/worker module paths are captured in
`hip_test_loaded_runtime.log.gz`. This aligns native loading with the SDK used by
the benchmark, without modifying System32 or the shared AMGX build directories.

The 16-case performance data and complex-vector comparison remain the measured
`1bcf4bc` library snapshot. Final compilation hashes for the closing allocation
patch are recorded separately in `validation_manifest.json`; historical timing
samples are not relabelled as measurements of that later build.


<!-- MEASURED_RESULTS -->
## Measured results

Both backends executed 166 registered instances: 143 passed on both and 23 shared CUDA-baseline failures were excluded from the backend parity gate. Backend differences: 0. The 3 known empty-loop cases are identified in the JSON.

Medians of five synchronized setup/solve repetitions after three warmups. CUDA/HIP total above 1 means HIP was faster. Times are milliseconds.

| Configuration | Grid | CUDA setup | CUDA solve | HIP setup | HIP solve | CUDA/HIP total | Relative solution L2 difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| FGMRES_AGGREGATION | 32³ | 9.308 | 28.243 | 37.727 | 52.251 | 0.418 | 3.385e-16 |
| PCG_AGGREGATION_JACOBI | 32³ | 8.530 | 18.328 | 44.506 | 141.314 | 0.145 | 2.741e-16 |
| PBICGSTAB_AGGREGATION_W_JACOBI | 32³ | 7.136 | 175.556 | 28.695 | 1225.436 | 0.146 | 4.485e-16 |
| PBICGSTAB_CLASSICAL_JACOBI | 32³ | 9.551 | 4.534 | 33.344 | 41.564 | 0.188 | 3.773e-16 |
| FGMRES_CLASSICAL_AGGRESSIVE_PMIS | 32³ | 9.174 | 8.523 | 47.433 | 77.614 | 0.142 | 5.512e-16 |
| FGMRES_AGGREGATION | 64³ | 19.457 | 100.476 | 61.372 | 189.312 | 0.477 | 5.735e-16 |
| PCG_AGGREGATION_JACOBI | 64³ | 16.139 | 59.456 | 62.946 | 211.502 | 0.275 | 4.274e-16 |
| PBICGSTAB_AGGREGATION_W_JACOBI | 64³ | 14.461 | 2102.300 | 46.214 | 14301.521 | 0.148 | 4.262e-16 |
| PBICGSTAB_CLASSICAL_JACOBI | 64³ | 44.292 | 23.839 | 71.238 | 150.996 | 0.306 | 6.271e-16 |
| FGMRES_CLASSICAL_AGGRESSIVE_PMIS | 64³ | 22.406 | 26.084 | 70.893 | 266.707 | 0.144 | 4.702e-16 |
| FGMRES_AGGREGATION | 100³ | 44.078 | 571.584 | 98.450 | 645.652 | 0.826 | 6.268e-16 |
| PCG_AGGREGATION_JACOBI | 100³ | 33.022 | 254.412 | 92.853 | 399.238 | 0.585 | 4.621e-16 |
| PBICGSTAB_AGGREGATION_W_JACOBI | 100³ | 31.557 | 17763.676 | 75.591 | 109199.001 | 0.163 | 1.827e-07 |
| PBICGSTAB_CLASSICAL_JACOBI | 100³ | 173.403 | 67.707 | 177.869 | 419.114 | 0.404 | 6.203e-16 |
| FGMRES_CLASSICAL_AGGRESSIVE_PMIS | 100³ | 64.211 | 85.470 | 122.983 | 753.354 | 0.171 | 1.003e-15 |
| HELMHOLTZ_COMPLEX_GMRES | 32³ | 0.807 | 304.128 | 5.896 | 1023.141 | 0.296 | 4.513e-16 |

Maximum measured true relative residual across the 15 real cases: CUDA 9.372020e-07, HIP 9.664184e-07 (official tolerance 1e-6).

Complex full-vector relative L2 difference: **4.512786e-16**, required <1e-11. Relative error to the manufactured exact solution: CUDA 2.896178e-13, HIP 2.896195e-13.

The complete complex vectors are retained in `complex_solutions.npz` (keys `cuda`, `hip`), allowing an independent full-vector comparison without rerunning GPU solvers. Full raw real vectors are reproducible local artifacts excluded from git.

Canonical results are `cross_gpu_results.json` and `unit_comparison.json`. Files labelled `pre_fix`, `pre_complex`, `validation`, or diagnostic/probe logs retain the investigation history and are not additional final measurements.

Full-suite counts above use the final framework status. The pre-guard HIP log contains a Dense LU first-attempt process error followed by PASS on retry; see attempt histories and the final zero-byte closure notes. The closing guard patch received compilation validation only.
