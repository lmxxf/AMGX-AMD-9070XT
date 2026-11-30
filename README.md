<p align="center">
  <img src="doc/logo-banner.svg" alt="AMGX on AMD ROCm / HIP" width="860"/>
</p>

<p align="center">
  <a href="README.md"><b>English</b></a> · <a href="README_zh-CN.md"><b>简体中文</b></a>
</p>

# AMGX on AMD ROCm / HIP (`RX 9070 XT` & Cross-Platform Dual-Backend Port)

A complete, single-source port of NVIDIA's production GPU algebraic multigrid solver library, **[`NVIDIA/AMGX`](https://github.com/NVIDIA/AMGX) (605 core source files, 188,069 lines of C++/CUDA, BSD-3-Clause)**, to **AMD ROCm / HIP**, with extensive RDNA4 optimization. The compatibility layer, library bridges, and performance optimizations add just **`2,123` lines**, retaining **`99.87%`** of the upstream code.

Fully validated on **AMD Radeon RX 9070 XT (`gfx1201`) with Linux ROCm 10.2 (Ubuntu 24.04 / WSL2 `librocdxg`) and Windows ROCm 10.2**, while retaining single-source support for the **NVIDIA CUDA 13.0 (`DGX Spark GB10 sm_121`)** backend. In full-double-precision `FP64` problems with one million degrees of freedom (`100³`, `6,940,000` nonzeros) and complex `dZZI` Helmholtz solves, the **consumer `RX 9070 XT` under WSL2 Linux outperforms the NVIDIA `DGX Spark GB10` across these workloads (`1.26×–1.82×` faster)**, with solution vectors agreeing to `10⁻¹⁶` machine precision.

AMD's latest [official `ROCm 10.2` CUDA API compatibility table](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/reference/supported_apis.html) lists compatibility layers for `cuBLAS`, `cuSPARSE`, `cuSOLVER`, and even `cuTENSOR`, but **`AMGX` has long been absent** (also listed as `N/A` in earlier migration guides). Alternatives such as `rocALUTION` and `Ginkgo` do not share AMGX's C interface or JSON configuration format. This repository provides `libamgxsh.so` (Linux) and `amgxsh.dll` (Windows) with **100% drop-in binary compatibility with the standard `include/amgx_c.h` C API and the full JSON configuration format**, together with **one-command integration suites and linking guides for `OpenFOAM`, `PETSc`, and `pyamgx`**—without git submodules or out-of-process daemons.

---

## I. Repository layout

When exploring a fresh clone, distinguish the **new integration suites and porting layer** from the **upstream NVIDIA solver sources**:

```text
AMGX-AMD-9070XT/
├── CMakeLists.txt                # Top-level dual-backend build (AMGX_BACKEND=HIP or CUDA; keep .cu filenames and pass -x hip)
├── DevHistory.md                 # [NEW] Porting retrospective: source reuse, 8 cross-platform pitfalls, 5 upstream bugs, and 4 performance optimizations
├── scripts/                      # [NEW] One-command cross-platform build scripts
│   ├── build_hip_linux.sh        #   ├─ One-command Linux / WSL2 ROCm build and installation (automatic local gfx detection)
│   └── remote_build_9070xt.py    #   └─ Windows 11 Clang-HIP + MSVC build driver
├── ecosystem/                    # [NEW] One-command Linux installation, bridge sources, and 3D validation for three open-source engineering/scientific packages
│   ├── openfoam_cfd/             #   ├─ OpenFOAM in-process plugin (plugin/amgxFoamSolver.C) and 64³ 3D cavity-flow demo
│   ├── petsc/                    #   ├─ PETSc v3.21.6 patches removing the nvcc requirement (patches/) and native -pc_type amgx 3D Poisson validation
│   ├── pyamgx/                   #   ├─ Unmodified official Python bindings and 80³ strongly anisotropic 3D heat-conduction demo (22.09x speedup)
│   └── ev_battery_cooling/       #   └─ [Visual CAE Demo] 1.08M-cell 3D EV battery serpentine liquid-cooling plate simulation & thermal dashboard PNG
├── benchmarks/                   # [NEW] Cross-machine benchmark suite (RX 9070 XT vs DGX Spark GB10)
│   └── cross_gpu_benchmark/      #   └─ 166 upstream test instances, 32³~100³ benchmarks up to one million rows in FP64 / complex dZZI, and raw JSON
│
├── include/                      # Core public headers and device templates
│   ├── amgx_c.h                  #   ├─ Public standard C API (the only interface header external software needs)
│   ├── amgx_hip_compat.h         #   ├─ [NEW] 472-line HIP<->CUDA runtime mapping header and separate complex POD types that avoid vector-operator conflicts
│   └── sm_utils.inl              #   └─ Single location for inline assembly (PTX bit-operation replacements and Wave32 / Wave64 shuffle compatibility)
├── src/                          # 188K lines of upstream AMGX solver code (605 source files, 531 entirely unchanged)
│   ├── amgx_cusparse.cu          #   ├─ Sparse-operator wrappers (ROCm CSR_ALG2, persistent workspaces, and custom kernels for up to 32K rows)
│   ├── amgx_cublas.cu            #   ├─ Dense BLAS wrappers (including a dedicated DevicePointerBlas handle for chained device-pointer operations)
│   ├── amgx_cusolverDn.cu        #   ├─ Dense LU wrappers for the coarsest grid level (cuSOLVER / hipSOLVER)
│   ├── global_thread_handle.cu   #   ├─ Global thread and memory-pool management (including the default asynchronous GPU pool ReleaseThreshold retention policy)
│   ├── aggregation/              #   ├─ Algebraic multigrid: aggregation-based pairwise coarsening and hierarchy construction
│   ├── classical/                #   ├─ Algebraic multigrid: classical Ruge-Stüben / PMIS coarsening and interpolation
│   ├── cycles/                   #   ├─ Multigrid cycle scheduling (V-Cycle / W-Cycle / F-Cycle)
│   ├── solvers/                  #   ├─ Outer Krylov solvers (PCG / FGMRES / GMRES / BiCGSTAB) and smoothers (Jacobi / multicolor GS / ILU)
│   ├── matrix_coloring/          #   ├─ Parallel sparse-matrix graph coloring
│   ├── eigensolvers/             #   ├─ Sparse eigensolvers (Lanczos / Arnoldi / LOBPCG)
│   ├── distributed/              #   ├─ Multi-GPU distributed MPI communication and halo exchange
│   ├── configs/                  #   ├─ Dozens of upstream JSON solver presets (such as FGMRES_AGGREGATION.json)
│   └── tests/                    #   └─ 60 upstream self-contained unit-test source files (166 registered test instances)
├── examples/                     # Minimal upstream C API examples (such as amgx_capi.c)
└── external/rapidjson/           # Bundled header-only JSON configuration parser
```

---

## II. Building from scratch: AMD GPU targets and both backends

The core installation artifacts are placed in `build-hip/install/`. All integrations link against these two standard components:

- **Headers**: `build-hip/install/include/amgx_c.h`, `amgx_config.h`
- **Shared library**: `build-hip/install/lib/libamgxsh.so` (`amgxsh.dll` on Windows)

### 1. Prerequisites: install ROCm, optionally for a single GPU architecture

Use Ubuntu 22.04 / 24.04 (native Linux or Windows 11 WSL2), `cmake (>= 3.18)`, `ninja-build`, and the ROCm development packages, including `amdclang++`, `hipblas`, `hipsparse`, `hipsolver`, `hiprand`, and `rocthrust`.

- **If a standard full ROCm installation is already available at `/opt/rocm`**, proceed directly to the build step.
- **To save disk space—for example, by installing packages for just one GPU architecture in WSL2, with a total download of approximately 688 MB**—find your GPU's `gfx` target in the table below and replace the `gfx1201` suffix in the package names:

  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential cmake ninja-build git python3 \
    amdrocm-llvm-dev10.2 amdrocm-runtime-dev10.2 amdrocm-core-sdk10.2 \
    amdrocm-blas-dev10.2 amdrocm-blas10.2-gfx1201 \
    amdrocm-sparse-dev10.2 amdrocm-sparse10.2-gfx1201 \
    amdrocm-solver-dev10.2 amdrocm-solver10.2-gfx1201 \
    amdrocm-rand-dev10.2 amdrocm-rand10.2-gfx1201
  ```

### 2. Targeting different AMD GPUs

`scripts/build_hip_linux.sh` uses `rocminfo` to detect the local AMD GPU target automatically. Set `-DAMGX_HIP_ARCHITECTURES=...` to select a target explicitly, or use a semicolon-separated list to include multiple GPU generations:

| GPU family and common models | Hardware wavefront | `AMGX_HIP_ARCHITECTURES` target | Validation status |
| :--- | :--- | :--- | :--- |
| **Radeon RX 9070 XT / 9070** (RDNA 4) | Wave32 | **`gfx1201`** | Primary fully validated hardware (WSL2 Linux & Windows) |
| **Radeon RX 7900 XTX / XT / W7900** (RDNA 3) | Wave32 | **`gfx1100`** | Wave32; select this target when building |
| **Ryzen AI Max+ 395 / Radeon 8060S** (Strix Halo) | Wave32 | **`gfx1151`** | Unified-memory APU; select this target when building |
| **Radeon RX 6900 XT / 6800 XT** (RDNA 2) | Wave32 | **`gfx1030`** | Wave32; select this target when building |
| **Instinct MI210 / MI250 / MI250X** (CDNA 2) | Wave64 | **`gfx90a`** | `include/sm_utils.inl` isolates the two logical half-waves of Wave64 (source-level compatibility) |
| **Instinct MI300X / MI300A** (CDNA 3) | Wave64 | **`gfx942`** | `include/sm_utils.inl` isolates the two logical half-waves of Wave64 (source-level compatibility) |

> To identify your GPU target, run: `rocminfo | grep -oE 'gfx[0-9a-z]{3,}' | head -n 1`

**Option A: build and install with the provided script (recommended)**

```bash
git clone https://github.com/lmxxf/AMGX-AMD-9070XT.git
cd AMGX-AMD-9070XT

# 1) Detect the local AMD GPU, build, and install to ./build-hip/install:
bash scripts/build_hip_linux.sh build-hip -DAMGX_BUILD_CORE_TESTS=ON

# 2) Explicitly target another AMD GPU (RX 7900 XTX gfx1100 in this example):
bash scripts/build_hip_linux.sh build-hip -DAMGX_HIP_ARCHITECTURES=gfx1100 -DAMGX_BUILD_CORE_TESTS=ON

# 3) Build a single binary package for multiple GPU generations:
bash scripts/build_hip_linux.sh build-hip "-DAMGX_HIP_ARCHITECTURES=gfx1030;gfx1100;gfx1201;gfx90a;gfx942"

# Run the upstream smoke tests (14 / 14 PASSED indicates a working build):
./build-hip/src/amgx_tests_launcher
```

**Option B: configure and build directly with CMake**

For integration into an existing build pipeline, the equivalent CMake commands are below. The `.cu` source filenames remain unchanged: CMake passes `-x hip` and `-include include/amgx_hip_compat.h` to `amdclang++` automatically.

```bash
export ROCM_PATH=/opt/rocm   # Use /opt/rocm/core-10.2 for the split-package installation

cmake -S . -B build-hip -G Ninja \
  -DAMGX_BACKEND=HIP \
  -DAMGX_ROCM_ROOT="$ROCM_PATH" \
  -DAMGX_HIP_ARCHITECTURES="gfx1201" \
  -DCMAKE_C_COMPILER="$ROCM_PATH/bin/amdclang" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
  -DCMAKE_NO_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build-hip/install"

cmake --build build-hip --parallel $(nproc) --target amgx amgxsh amgx_capi amgx_tests_launcher
cmake --install build-hip
```

---

## III. Linking `libamgxsh.so` with open-source engineering and scientific software

Set the installation path with `export AMGX_DIR=/abs/path/to/AMGX-AMD-9070XT/build-hip/install` and the ROCm path with `export ROCM_PATH=/opt/rocm` (or `/opt/rocm/core-10.2`).

The `ecosystem/` directory provides both **one-command validation scripts requiring no manual configuration** and plugins/patches that can be reused in your own projects:

| Upstream software | Application area | One-command installation and build | One-command 3D PDE / CFD validation demo |
| :--- | :--- | :--- | :--- |
| **1. [`OpenFOAM`](ecosystem/openfoam_cfd/README.md)** | Open-source computational fluid dynamics (CFD) | `bash ecosystem/openfoam_cfd/install_linux.sh` | `bash ecosystem/openfoam_cfd/run_demo_linux.sh` |
| **2. [`PETSc`](ecosystem/petsc/README.md)** | Scientific computing and multiphysics finite-element infrastructure | `bash ecosystem/petsc/install_linux.sh` | `bash ecosystem/petsc/run_demo_linux.sh` |
| **3. [`pyamgx`](ecosystem/pyamgx/README.md)** | Official Python / SciPy sparse-solver interface | `bash ecosystem/pyamgx/install_linux.sh` | `bash ecosystem/pyamgx/run_demo_linux.sh` |
| **4. [`EV Battery Cooling`](ecosystem/ev_battery_cooling/README.md)** | **1.08M-cell 3D EV battery serpentine liquid-cooling CAE simulation + visual dashboard** | `bash ecosystem/ev_battery_cooling/install_linux.sh` | `bash ecosystem/ev_battery_cooling/run_demo_linux.sh` |

<p align="center">
  <img src="ecosystem/ev_battery_cooling/results/ev_battery_cooling_dashboard.png" alt="3D EV Battery Pack Liquid-Cooling Plate Simulation on RX 9070 XT" width="880"/>
</p>

The following sections explain **how to link these components into existing projects and production cases**.

### 1. OpenFOAM: an in-process shared-library plugin, with no OpenFOAM source changes

- **Linking architecture**: standard OpenFOAM solvers such as `icoFoam`, `pisoFoam`, and `simpleFoam` **do not need to be recompiled**. They load the plugin dynamically at runtime and call AMGX in the same process:

  ```text
  icoFoam / simpleFoam  ──dlopen──▶  libamgxFoamSolver.so  ──link──▶  libamgxsh.so  ──▶  ROCm GPU
  ```

- **Step 1: build the bridge plugin, `libamgxFoamSolver.so`**

  The plugin sources are in `ecosystem/openfoam_cfd/plugin/`. Its `Make/options` links directly to the AMGX C API using `-I$(AMGX_DIR)/include -L$(AMGX_DIR)/lib -Wl,-rpath,$(AMGX_DIR)/lib -lamgxsh`. After activating the OpenFOAM environment with `source /path/to/OpenFOAM/etc/bashrc`, run:

  ```bash
  export AMGX_DIR=/abs/path/to/AMGX-AMD-9070XT/build-hip/install
  export AMGX_FOAM_LIBBIN=$FOAM_USER_LIBBIN
  cd ecosystem/openfoam_cfd/plugin && wmake libso
  ```

  Ubuntu 24.04 users of the apt `openfoam` package can instead run `bash ecosystem/openfoam_cfd/install_linux.sh` to fetch matching headers automatically and build `ecosystem/openfoam_cfd/lib/libamgxFoamSolver.so`.

- **Step 2: enable GPU pressure solves in your OpenFOAM case**

  Edit only two dictionary files in the case directory; the mesh and boundary files stay unchanged:

  1. Add the plugin-loading entry at the end of `system/controlDict`:

     ```foam
     libs ("libamgxFoamSolver.so");
     ```

  2. In `system/fvSolution`, set the `solver` for pressure `p` (or `p_rgh`) to `AMGX`:

     ```foam
     solvers
     {
         p
         {
             solver          AMGX;
             tolerance       1e-07;
             relTol          0;
         }
     }
     ```

  3. Select the AMGX JSON configuration and run any solver. The plugin caches the sparse topology across PISO iterations and time steps to avoid rebuilding the hierarchy:

     ```bash
     export LD_LIBRARY_PATH="$AMGX_FOAM_LIBBIN:$AMGX_DIR/lib:$ROCM_PATH/lib:$LD_LIBRARY_PATH"
     export AMGX_FOAM_CONFIG=/abs/path/to/AMGX-AMD-9070XT/ecosystem/openfoam_cfd/config/amgx.json
     icoFoam -case /path/to/your_case
     ```

### 2. PETSc: remove the upstream `nvcc` requirement and enable native `-pc_type amgx`

- **Why the default configuration fails**: upstream PETSc's `config/BuildSystem/config/packages/amgx.py` hard-codes a check for `nvcc`, the CUDA compiler. On a ROCm-only AMD system, configuring `--with-amgx-dir` therefore fails immediately.
- **Step 1: apply the small two-file PETSc patch and link `libamgxsh.so`**

  The supplied patch, [`ecosystem/petsc/patches/petsc-v3.21.6-rocm-amgx.patch`](ecosystem/petsc/patches/petsc-v3.21.6-rocm-amgx.patch), only removes the CUDA requirement in `amgx.py` and adapts HIP device queries in `amgx.cxx`. It preserves the standard host `AIJ/Vec` to GPU `PCAMGX` path:

  ```bash
  git clone --depth 1 --branch v3.21.6 https://gitlab.com/petsc/petsc.git
  cd petsc
  git apply /abs/path/to/AMGX-AMD-9070XT/ecosystem/petsc/patches/petsc-v3.21.6-rocm-amgx.patch

  export AMGX_DIR=/abs/path/to/AMGX-AMD-9070XT/build-hip/install
  export ROCM_PATH=/opt/rocm

  python3 ./configure --prefix=/path/to/install/petsc-amgx \
    --with-debugging=0 --with-mpi=1 --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 \
    --with-cuda=0 --with-hip=0 \
    --with-amgx-dir="$AMGX_DIR" \
    --with-blaslapack-lib=-lopenblas \
    'CXXFLAGS=-std=c++17' \
    "LDFLAGS=-Wl,-rpath,$AMGX_DIR/lib -Wl,-rpath,$ROCM_PATH/lib"

  make -j$(nproc) all && make install
  ```

- **Step 2: build and run your own PETSc C / C++ program**

  Application code does not need to include AMGX headers. Build a standard PETSc `KSP` application linked against `libpetsc.so`; passing `-pc_type amgx` at runtime selects the AMD GPU backend:

  ```bash
  export PKG_CONFIG_PATH="/path/to/install/petsc-amgx/lib/pkgconfig:$PKG_CONFIG_PATH"
  mpicc -O2 my_solver.c $(pkg-config --cflags --libs PETSc) -Wl,-rpath,/path/to/install/petsc-amgx/lib -o my_solver

  # Select the GPU algebraic multigrid preconditioner at runtime without changing code:
  ./my_solver -ksp_type fgmres -pc_type amgx -ksp_rtol 1e-8
  ```

### 3. Python / SciPy (`pyamgx`): link the unmodified upstream bindings directly

- **Step 1: build the official `shwina/pyamgx` bindings against `libamgxsh.so`**

  Upstream `pyamgx` calls the standard `amgx_c.h` interface through Cython and does not require `CuPy`. Set the include path, library path, and `rpath` through environment variables to build it into any Python virtual environment:

  ```bash
  export AMGX_DIR=/abs/path/to/AMGX-AMD-9070XT/build-hip/install
  export AMGX_BUILD_DIR="$AMGX_DIR"
  export LDFLAGS="-Wl,-rpath,$AMGX_DIR/lib -Wl,-rpath,$ROCM_PATH/lib"

  pip install numpy scipy cython
  pip install --no-build-isolation git+https://github.com/shwina/pyamgx.git
  ```

- **Step 2: upload a `scipy.sparse.csr_matrix` directly from Python and solve on the AMD GPU**

  ```python
  import numpy as np, scipy.sparse as sp, pyamgx

  pyamgx.initialize()
  cfg = pyamgx.Config().create_from_dict({
      "config_version": 2,
      "solver": {
          "solver": "PCG", "max_iters": 200, "tolerance": 1e-8, "convergence": "RELATIVE_INI",
          "preconditioner": {"solver": "AMG", "algorithm": "AGGREGATION", "selector": "SIZE_2"}
      }
  })
  rsc = pyamgx.Resources().create_simple(cfg)
  A_gpu, b_gpu, x_gpu = pyamgx.Matrix().create(rsc, mode="dDDI"), pyamgx.Vector().create(rsc, mode="dDDI"), pyamgx.Vector().create(rsc, mode="dDDI")
  solver = pyamgx.Solver().create(rsc, cfg, mode="dDDI")

  # Assume A_csr is a scipy.sparse.csr_matrix (float64) and rhs is a NumPy array:
  A_gpu.upload_CSR(A_csr)
  b_gpu.upload(rhs)
  x_gpu.upload(np.zeros_like(rhs))

  solver.setup(A_gpu)
  solver.solve(b_gpu, x_gpu)
  solution = x_gpu.download()   # Download the solution as a NumPy array
  ```

### 4. Link `libamgxsh.so` directly into your own C / C++ solver

Custom C/C++ finite-element or fluid-dynamics applications need only `#include <amgx_c.h>`. The interface uses a pure C ABI: build your main program with ordinary `gcc / g++`, without `hipcc`:

```bash
g++ -O3 my_cfd_app.cpp \
  -I"$AMGX_DIR/include" \
  -L"$AMGX_DIR/lib" -Wl,-rpath,"$AMGX_DIR/lib" -Wl,-rpath,"$ROCM_PATH/lib" \
  -lamgxsh -o my_cfd_app
```

For CMake projects:

```cmake
target_include_directories(my_cfd_app PRIVATE "${AMGX_DIR}/include")
target_link_libraries(my_cfd_app PRIVATE "${AMGX_DIR}/lib/libamgxsh.so")
set_target_properties(my_cfd_app PROPERTIES BUILD_RPATH "${AMGX_DIR}/lib;${ROCM_PATH}/lib")
```

---

## IV. Validation results

### 1. Three upstream integrations: native, in-process `libamgxsh.so` calls on WSL2 Linux

1. **OpenFOAM: 3D transient incompressible flow ([`ecosystem/openfoam_cfd/`](ecosystem/openfoam_cfd/README.md))**
   - The standard `icoFoam` solver runs **without source changes**, loading `libamgxFoamSolver.so -> libamgxsh.so` in-process to solve the pressure Poisson equation. LDU→CSR slot mappings and matrix structure are cached across PISO steps: `setup: 1, resetup: 19, rhs_only: 20`.
   - A `64³` 3D lid-driven cavity (`262,144` hexahedral cells, `1.81` million nonzeros), with 20 time steps and 40 pressure solves: after hot-path optimization, the 40 pressure solves alone take **`3.11 s`**, compared with `4.84 s` for native CPU `GAMG` on the same machine—a **`1.56×`** speedup. The full 3D velocity field `U` has a relative L2 error of **`4.77 × 10⁻⁹`**, and the pressure field `p` has a relative L2 error of **`5.94 × 10⁻⁶`**.
2. **PETSc: native `-pc_type amgx` on ROCm, with no CUDA ([`ecosystem/petsc/`](ecosystem/petsc/README.md))**
   - Two small build patches remove the hard dependency on `nvcc` in upstream PETSc's `amgx.py`, enabling `--with-amgx-dir` and **`-ksp_type fgmres -pc_type amgx`** natively in `PETSc v3.21.6` on ROCm-only AMD Linux systems.
   - A `64³` 3D Poisson problem with a nonuniform source (`262,144` degrees of freedom): after hot-path optimization, GPU `-pc_type amgx` achieves a steady-state median solve time of **`101.32 ms`**, compared with `151.51 ms` for single-threaded CPU `-pc_type gamg`—a **`1.50×`** speedup. The relative L2 difference between the two solutions is **`1.06 × 10⁻¹⁰`**.
3. **pyamgx: official bindings and 3D anisotropic heat conduction with 512,000 degrees of freedom ([`ecosystem/pyamgx/`](ecosystem/pyamgx/README.md))**
   - Upstream [`shwina/pyamgx`](https://github.com/shwina/pyamgx) builds directly against `libamgxsh.so` **without source changes**. All 18 official tests that do not require CuPy pass: **`18 / 18 (100%) PASSED`**.
   - Steady-state heat conduction on an `80 × 80 × 80` grid (`512,000` degrees of freedom, `3.545` million nonzeros, $100:1:0.1$ anisotropy and a discontinuous spherical inclusion): Linux ROCm on `RX 9070 XT` takes just **`89.93 ms`** for an 8-iteration steady-state solve, compared with `1.987 s` for SciPy on the same machine's CPU—a **`22.09×`** speedup. The relative L2 error against the CPU solution is **`8.85 × 10⁻¹⁰`**.

### 2. Identical behavior across both backends: `166` registered upstream test instances

All 60 upstream `src/tests/*.cu` translation units were audited. The 47 self-generating test units that do not require external private matrix files were enabled, registering **166 test instances**:

- **NVIDIA DGX Spark GB10 (CUDA 13.0)**: `143 PASSED` / `23` upstream baseline exclusions
- **AMD Radeon RX 9070 XT (ROCm 10.2 HIP)**: `143 PASSED` / the same `23` upstream baseline exclusions
- **CUDA vs HIP backend differences**: **`0`** (see [`benchmarks/cross_gpu_benchmark/README.md`](benchmarks/cross_gpu_benchmark/README.md))

### 3. Million-degree-of-freedom (`100³`) and complex nonsymmetric systems: WSL2 Linux `RX 9070 XT` vs Linux `DGX Spark GB10`

Measurements use 3 warmup runs followed by 5 synchronized timed runs in the same process, reporting the median. Workloads use double precision `FP64` `dDDI` or complex double precision `dZZI`, with matrices up to **`1,000,000` rows and `6,940,000` nonzeros**. Raw data: [`benchmarks/cross_gpu_benchmark/wsl_hip_results.json`](benchmarks/cross_gpu_benchmark/wsl_hip_results.json) and [`cuda_results.json`](benchmarks/cross_gpu_benchmark/cuda_results.json).

| Solver configuration | Grid size (rows / nonzeros) | GB10 CUDA Setup (ms) | GB10 CUDA Solve (ms) | RX 9070 XT WSL2 Setup (ms) | RX 9070 XT WSL2 Solve (ms) | 9070 XT vs GB10 solve speedup | Relative L2 difference between complete solution vectors |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FGMRES_AGGREGATION` | `32³` (`32.8K` / `223K`) | 9.31 | 28.24 | 31.09 | 35.34 | `0.80×` | **`4.50e-16`** |
| `FGMRES_AGGREGATION` | `64³` (`262K` / `1.81M`) | 19.46 | 100.48 | 54.48 | **97.76** | **`1.03×`** | **`7.44e-16`** |
| `PBICGSTAB_CLASSICAL_JACOBI` | `64³` (`262K` / `1.81M`) | 44.29 | 23.84 | 62.54 | **23.95** | **`1.00×`** | **`6.64e-16`** |
| **`FGMRES_AGGREGATION`** | **`100³` (`1.00M` / `6.94M`)** | 44.08 | 571.58 | 95.14 | **337.27** | **🏆 `1.69×`** | **`6.47e-16`** |
| **`PCG_AGGREGATION_JACOBI`** | **`100³` (`1.00M` / `6.94M`)** | 33.02 | 254.41 | 78.66 | **202.19** | **🏆 `1.26×`** | **`5.26e-16`** |
| **`PBICGSTAB_CLASSICAL_JACOBI`** | **`100³` (`1.00M` / `6.94M`)** | 173.40 | 67.71 | **173.32** | **51.74** | **🏆 `1.31×`** | **`5.46e-16`** |
| **`FGMRES_CLASSICAL_AGGRESSIVE_PMIS`** | **`100³` (`1.00M` / `6.94M`)** | 64.21 | 85.47 | 116.12 | **65.59** | **🏆 `1.30×`** | **`5.34e-16`** |
| **`HELMHOLTZ_COMPLEX_GMRES` (`dZZI`)** | `32³` complex nonsymmetric indefinite system | 0.81 | 304.13 | 4.82 | **166.68** | **🏆 `1.82×`** | **`4.13e-16`** |

---

## V. Other platform build options: Windows ROCm / NVIDIA CUDA

- **Windows 11 + ROCm Clang-HIP + MSVC (`amgxsh.dll`)**: see [`scripts/README.md`](scripts/README.md) and [`scripts/remote_build_9070xt.py`](scripts/remote_build_9070xt.py).
- **Native NVIDIA CUDA backend (`libamgxsh.so`)**:

  ```bash
  cmake -S . -B build-cuda -G Ninja -DAMGX_BACKEND=CUDA -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=90;120;121"
  cmake --build build-cuda --parallel 12 --target amgxsh amgx_capi amgx_tests_launcher
  ```

- **Full porting retrospective: source-reuse details, 8 cross-platform pitfalls, 5 upstream NVIDIA bug fixes, and four WSL2 hot-path optimizations**: see **[`DevHistory.md`](DevHistory.md)**.
- For the original upstream documentation, see [`README_UPSTREAM_NVIDIA.md`](README_UPSTREAM_NVIDIA.md). This project is licensed under **BSD-3-Clause** ([`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt)).
