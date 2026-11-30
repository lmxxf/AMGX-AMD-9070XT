# AMGX on AMD ROCm / HIP (`RX 9070 XT` & Cross-Platform Dual-Backend Port)

将英伟达官方工业级 GPU 代数多重网格求解器库 **[`NVIDIA/AMGX`](https://github.com/NVIDIA/AMGX)（605 个核心代码文件、188,069 行 C++/CUDA 代码，BSD-3-Clause）** 完整同源移植并针对 RDNA4 深度调优至 **AMD ROCm / HIP**（核心兼容、桥接与性能调优总计仅新增 **`1,911` 行**，原版代码复用率 **`99.88%`**）。

已在 **AMD Radeon RX 9070 XT (`gfx1201`) + Linux ROCm 10.2 (Ubuntu 24.04 / WSL2 `librocdxg`) 及 Windows ROCm 10.2** 真机完整跑通，同时保留 **NVIDIA CUDA 13.0 (`DGX Spark GB10 sm_121`)** 双后端同源构建支持。在百万自由度（`100³`、`694` 万非零元）全双精度 `FP64` 与复数 `dZZI` Helmholtz 求解中，**消费级 `RX 9070 XT`（WSL2 Linux）全线反超英伟达 `DGX Spark GB10`（快 `1.26× ～ 1.82×`）**，解向量保持 `10⁻¹⁶` 机器精度一致。

在 AMD 官方《ROCm 库迁移对照表》中，`AMGX` 长期被标注为 **`N/A`（无直接平替）**——尽管存在 `rocALUTION` 或 `Ginkgo`，但它们的 C 接口与 JSON 配置文件格式与 `AMGX` 不兼容。本仓库提供 **`include/amgx_c.h` 标准 C API 与全套 JSON 配置 100% 原位二进制兼容** 的 `libamgxsh.so`（Linux）与 `amgxsh.dll`（Windows），并提供 **`OpenFOAM`、`PETSc`、`pyamgx` 三大开源工业/科学软件的 Linux 一键安装与进程内直连套件**（无 git submodule、无外部守护进程）。

---

## Linux 一键编译与三大开源软件直连指南

### 第 1 步：一键编译安装 Linux ROCm 版 `libamgxsh.so`
前置条件：Ubuntu 24.04（原生 Linux 或 WSL2）已安装 ROCm（如最小化单架构包 `amdrocm-*-10.2`）、`cmake` 与 `ninja-build`。

```bash
git clone https://github.com/lmxxf/AMGX-AMD-9070XT.git
cd AMGX-AMD-9070XT

# 默认架构 gfx1201，其他 AMD 卡 / 海光 DCU 可传 -DAMGX_HIP_ARCHITECTURES=gfx90a / gfx1100 等
bash scripts/build_hip_linux.sh build-hip -DAMGX_BUILD_CORE_TESTS=ON

# 运行原厂核心单元测试验证（14/14 PASSED）
./build-hip/src/amgx_tests_launcher
```
构建完成后，头文件与动态库自动安装至 `build-hip/install/`（`include/amgx_c.h`、`lib/libamgxsh.so`）。

### 第 2 步：三大开源仿真/科学计算软件一键安装与进程内直连运行

无需配置 git submodule，三大上游软件全部在同一个 Linux 进程内直接链接 `build-hip/install/lib/libamgxsh.so`：

| 上游开源软件 | 领域定位 | Linux 一键安装构建 | 一键运行三维 PDE / CFD 对账演示 |
| :--- | :--- | :--- | :--- |
| **1. [`OpenFOAM`](ecosystem/openfoam_cfd/README.md)** | 全球第一开源流体力学（CFD）软件 | `bash ecosystem/openfoam_cfd/install_linux.sh` | `bash ecosystem/openfoam_cfd/run_demo_linux.sh` |
| **2. [`PETSc`](ecosystem/petsc/README.md)** | 科学计算与多物理场 PDE 底座（原生 `-pc_type amgx`） | `bash ecosystem/petsc/install_linux.sh` | `bash ecosystem/petsc/run_demo_linux.sh` |
| **3. [`pyamgx`](ecosystem/pyamgx/README.md)** | 官方 Python / SciPy 稀疏求解接口 | `bash ecosystem/pyamgx/install_linux.sh` | `bash ecosystem/pyamgx/run_demo_linux.sh` |

---

## 核心验证战果总览

### 1. 三大真实上游生态软件（Linux 原生进程内直连 `libamgxsh.so`）
1. **`OpenFOAM` 三维瞬态不可压缩流体仿真（[`ecosystem/openfoam_cfd/`](ecosystem/openfoam_cfd/README.md)）**
   - 标准 `icoFoam` 求解器**源码零修改**，在进程内加载 `libamgxFoamSolver.so -> libamgxsh.so` 求解压力泊松方程（智能缓存 LDU→CSR 槽位与跨 PISO 步矩阵结构）；
   - `64³`（`262,144` 六面体单元、`181` 万非零元）三维顶盖驱动方腔流 20 个时间步（40 次压力求解）：40 次纯压力求解耗时 **`3.11 s`**（优于同机原生 CPU `GAMG` 的 `4.84 s`，快 **`1.56×`**），全场三维速度 `U` 相对 L2 误差 **`4.77 × 10⁻⁹`**，压力场 `p` 相对 L2 误差 **`5.94 × 10⁻⁶`**。
2. **`PETSc` 无 CUDA 纯 ROCm 原生 `-pc_type amgx`（[`ecosystem/petsc/`](ecosystem/petsc/README.md)）**
   - 仅用两处轻量构建补丁解除上游 PETSc `amgx.py` 对 `nvcc` 的硬绑定，使 `PETSc v3.21.6` 在纯 AMD ROCm Linux 环境下原生启用 `--with-amgx-dir` 与命令行 **`-ksp_type fgmres -pc_type amgx`**；
   - `64³`（`262,144` 自由度）三维非均匀源项泊松方程：GPU `-pc_type amgx` 稳态求解中位数 **`101.32 ms`**（优于单线程 CPU `-pc_type gamg` 的 `151.51 ms`，**`1.50×`**），两解相对 L2 差异 **`1.06 × 10⁻¹⁰`**。
3. **`pyamgx` 官方绑定与 51.2 万自由度三维各向异性热传导（[`ecosystem/pyamgx/`](ecosystem/pyamgx/README.md)）**
   - 上游 [`shwina/pyamgx`](https://github.com/shwina/pyamgx) 源码**零修改**原位编译直连 `libamgxsh.so`，全部 18 项非 CuPy 官方单元测试 **`18 / 18 (100%) PASSED`**；
   - `80 × 80 × 80`（`512,000` 自由度、`354.5` 万非零元、$100:1:0.1$ 各向异性与球形夹杂跳变）稳态热传导：Linux ROCm `RX 9070 XT` 8 步迭代稳态求解仅 **`89.93 ms`**（较同机 SciPy CPU `1.987 s` **提速 `22.09×`**），相对 CPU 解 L2 误差 **`8.85 × 10⁻¹⁰`**。

### 2. 原厂自包含单元测试双后端零差异（`166` 项注册实例）
审计原厂 `src/tests/*.cu` 全部 60 个测试编译单元，启用全部 47 个不依赖外部私有矩阵文件的自生成测试单元（共 **166 个注册实例**）：
- **NVIDIA DGX Spark GB10 (CUDA 13.0)**：`143 PASSED` / `23` 上游基线排除项
- **AMD Radeon RX 9070 XT (ROCm 10.2 HIP)**：`143 PASSED` / `23` 相同上游基线排除项
- **CUDA vs HIP 后端行为差异（Backend Differences）**：**`0`**（详见 [`benchmarks/cross_gpu_benchmark/README.md`](benchmarks/cross_gpu_benchmark/README.md)）

### 3. 双机百万级自由度（`100³`）与复数非对称系统正面对决（WSL2 Linux `RX 9070 XT` vs Linux `DGX Spark GB10`）
同一进程 3 轮预热 + 5 轮同步计时取中位数（双精度 `FP64` `dDDI` / 复数双精度 `dZZI`，矩阵规模最高 **`1,000,000` 行、`6,940,000` 非零元**；原始数据见 [`benchmarks/cross_gpu_benchmark/wsl_hip_results.json`](benchmarks/cross_gpu_benchmark/wsl_hip_results.json) 与 [`cuda_results.json`](benchmarks/cross_gpu_benchmark/cuda_results.json)）：

| 求解器配置 | 网格规模（行数 / 非零元） | GB10 CUDA Setup (ms) | GB10 CUDA Solve (ms) | RX 9070 XT WSL2 Setup (ms) | RX 9070 XT WSL2 Solve (ms) | 9070 XT vs GB10 Solve 加速比 | 双机全解向量相对 L2 差异 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FGMRES_AGGREGATION` | `32³` (`32.8K` / `223K`) | 9.31 | 28.24 | 31.09 | 35.34 | `0.80×` | **`4.50e-16`** |
| `FGMRES_AGGREGATION` | `64³` (`262K` / `1.81M`) | 19.46 | 100.48 | 54.48 | **97.76** | **`1.03×`** | **`7.44e-16`** |
| `PBICGSTAB_CLASSICAL_JACOBI` | `64³` (`262K` / `1.81M`) | 44.29 | 23.84 | 62.54 | **23.95** | **`1.00×`** | **`6.64e-16`** |
| **`FGMRES_AGGREGATION`** | **`100³` (`1.00M` / `6.94M`)** | 44.08 | 571.58 | 95.14 | **337.27** | **🏆 `1.69×`** | **`6.47e-16`** |
| **`PCG_AGGREGATION_JACOBI`** | **`100³` (`1.00M` / `6.94M`)** | 33.02 | 254.41 | 78.66 | **202.19** | **🏆 `1.26×`** | **`5.26e-16`** |
| **`PBICGSTAB_CLASSICAL_JACOBI`** | **`100³` (`1.00M` / `6.94M`)** | 173.40 | 67.71 | **173.32** | **51.74** | **🏆 `1.31×`** | **`5.46e-16`** |
| **`FGMRES_CLASSICAL_AGGRESSIVE_PMIS`** | **`100³` (`1.00M` / `6.94M`)** | 64.21 | 85.47 | 116.12 | **65.59** | **🏆 `1.30×`** | **`5.34e-16`** |
| **`HELMHOLTZ_COMPLEX_GMRES` (`dZZI`)** | `32³` 复数非对称不定系统 | 0.81 | 304.13 | 4.82 | **166.68** | **🏆 `1.82×`** | **`4.13e-16`** |

---

## 其他平台构建入口（Windows ROCm / NVIDIA CUDA）

- **Windows 11 + ROCm Clang-HIP + MSVC (`amgxsh.dll`)**：见 [`scripts/README.md`](scripts/README.md) 与 [`scripts/remote_build_9070xt.py`](scripts/remote_build_9070xt.py)。
- **NVIDIA CUDA 原生后端 (`libamgxsh.so`)**：
  ```bash
  cmake -S . -B build-cuda -G Ninja -DAMGX_BACKEND=CUDA -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=90;120;121"
  cmake --build build-cuda --parallel 12 --target amgxsh amgx_capi amgx_tests_launcher
  ```
- **完整移植工程复盘（代码复用率账单、8 大跨平台暗雷与修复的 5 处英伟达原厂 Bug）**：详见 **[`DevHistory.md`](DevHistory.md)**。
- 上游原始文档见 [`README_UPSTREAM_NVIDIA.md`](README_UPSTREAM_NVIDIA.md)，遵循 **BSD-3-Clause** 开源许可（[`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt)）。
