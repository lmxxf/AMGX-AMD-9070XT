# AMGX on AMD ROCm / HIP (`RX 9070 XT` & Cross-Platform Dual-Backend Port)

将英伟达官方工业级 GPU 代数多重网格求解器库 **[`NVIDIA/AMGX`](https://github.com/NVIDIA/AMGX)（607 个源文件、188,694 行 C++/CUDA 代码，BSD-3-Clause）** 完整同源移植至 **AMD ROCm / HIP**（实机验证：**AMD Radeon RX 9070 XT `gfx1201` + Windows 11 ROCm 10.2**，同时保留 **NVIDIA CUDA 13.0 `DGX Spark GB10 sm_121`** 双后端同源构建与 Linux ROCm 构建入口）。

在 AMD 官方《ROCm 库迁移对照表》中，`AMGX` 长期被标注为 **`N/A`（无直接平替）**——尽管存在 `rocALUTION` 或 `Ginkgo`，但它们的 C 接口与 JSON 配置文件格式与 `AMGX` 完全不兼容，导致依赖 `libamgxsh.so` / `amgxsh.dll` 的上游工业流体/多物理场软件（`OpenFOAM`、`PETSc`、`pyamgx` 及各类自研 CFD/CAE 求解器）无法原位迁移。

本仓库实现了 **`include/amgx_c.h` 标准 C API 与全套 JSON 求解器配置 100% 原位二进制兼容** 的同源双后端版本，上游应用无需修改一行求解器调用代码即可直接挂载运行。

---

## 核心验证战果速览

### 1. 原厂自包含单元测试双后端零差异（`166` 项注册实例）
审计原厂 `src/tests/*.cu` 全部 60 个测试编译单元，启用全部 47 个不依赖外部私有矩阵文件的自生成测试单元（共 **166 个测试实例**）在双端实机运行：
- **NVIDIA DGX Spark GB10 (CUDA 13.0)**：`143 PASSED` / `23` 上游基线排除项
- **AMD Radeon RX 9070 XT (ROCm 10.2 HIP)**：`143 PASSED` / `23` 相同上游基线排除项
- **CUDA vs HIP 后端行为差异（Backend Differences）**：**`0`**（详见 [`benchmarks/cross_gpu_benchmark/README.md`](benchmarks/cross_gpu_benchmark/README.md)）

### 2. 双机百万级自由度（`100³`）与复数非对称系统机器精度对账
同一进程 3 轮预热 + 5 轮同步计时取中位数（双精度 `FP64` `dDDI` / 复数双精度 `dZZI`，矩阵规模最高 **`1,000,000` 行、`6,940,000` 非零元**）：

| 求解器配置 | 网格规模（行数 / 非零元） | GB10 CUDA Setup (ms) | GB10 CUDA Solve (ms) | RX 9070 XT HIP Setup (ms) | RX 9070 XT HIP Solve (ms) | 双机全解向量相对 L2 差异 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `FGMRES_AGGREGATION` | `32³` (`32.8K` / `223K`) | 9.31 | 28.24 | 37.73 | 52.25 | **`3.39e-16`** |
| `PCG_AGGREGATION_JACOBI` | `32³` (`32.8K` / `223K`) | 8.53 | 18.33 | 44.51 | 141.31 | **`2.74e-16`** |
| `PBICGSTAB_CLASSICAL_JACOBI` | `32³` (`32.8K` / `223K`) | 9.55 | 4.53 | 33.34 | 41.56 | **`3.77e-16`** |
| `FGMRES_CLASSICAL_AGGRESSIVE_PMIS` | `32³` (`32.8K` / `223K`) | 9.17 | 8.52 | 47.43 | 77.61 | **`5.51e-16`** |
| `FGMRES_AGGREGATION` | `64³` (`262K` / `1.81M`) | 19.46 | 100.48 | 61.37 | 189.31 | **`5.74e-16`** |
| `PCG_AGGREGATION_JACOBI` | `64³` (`262K` / `1.81M`) | 16.14 | 59.46 | 62.95 | 211.50 | **`4.27e-16`** |
| `FGMRES_AGGREGATION` | **`100³` (`1.00M` / `6.94M`)** | 44.08 | 571.58 | 98.45 | **645.65** | **`6.27e-16`** |
| `PCG_AGGREGATION_JACOBI` | **`100³` (`1.00M` / `6.94M`)** | 33.02 | 254.41 | 92.85 | **399.24** | **`4.62e-16`** |
| `PBICGSTAB_CLASSICAL_JACOBI` | **`100³` (`1.00M` / `6.94M`)** | 173.40 | 67.71 | 177.87 | 419.11 | **`6.20e-16`** |
| `FGMRES_CLASSICAL_AGGRESSIVE_PMIS` | **`100³` (`1.00M` / `6.94M`)** | 64.21 | 85.47 | 122.98 | 753.35 | **`1.00e-15`** |
| **`HELMHOLTZ_COMPLEX_GMRES` (`dZZI`)** | `32³` 复数非对称不定系统 | 0.81 | 304.13 | 5.90 | 1023.14 | **`4.51e-16`** |

> **注（Windows WDDM 发射延迟特征）**：`RX 9070 XT` 运行于 Windows 11 WDDM 驱动栈下，每次细碎粗网格小内核发射带约数十微秒的内核态提交开销，因此在 `32³` 小网格及指数级递归的 9 层 `W-Cycle`（`PBICGSTAB_AGGREGATION_W_JACOBI`，完整数据见 [`benchmarks/cross_gpu_benchmark/README.md`](benchmarks/cross_gpu_benchmark/README.md)）上开销明显；而在带宽主导的 **`100³`（100 万行）V-Cycle `FGMRES_AGGREGATION`** 上，消费级 `RX 9070 XT` 纯求解耗时追至 `GB10` 的 **88.5%**（`645.65 ms` vs `571.58 ms`），且全量实/复数解向量保持 `10⁻¹⁶ ~ 10⁻¹⁵` 机器精度一致。

---

### 3. 真实上游生态软件原位挂载验证

1. **[`ecosystem/pyamgx/`](ecosystem/pyamgx/README.md) —— 官方开源 `pyamgx` 原位挂载与 51.2 万自由度三维各向异性热传导**
   - 上游 [`shwina/pyamgx`](https://github.com/shwina/pyamgx) 绑定源码（`.pyx/.pxi`）**零修改**原位编译链接 `amgxsh.dll`；
   - Windows 平台全部 18 项非 CuPy 官方单元测试 **`18 / 18 (100%) PASSED`**（Spark CUDA 端含 CuPy 共 `40 / 40 PASSED`）；
   - `80 × 80 × 80`（`512,000` 自由度、`354.5` 万非零元，含 $100:1:0.1$ 强各向异性与球形夹杂跳变）稳态热传导方程：`RX 9070 XT` 8 步迭代稳态求解 **`0.1401 s`**，较同机 SciPy CPU CG（`3.1269 s`，510 步）**提速 `22.32×`**，与 CPU 解相对 L2 误差 `8.85e-10`、与 CUDA GPU 解相对 L2 差异 `8.63e-10`。

2. **[`ecosystem/openfoam_cfd/`](ecosystem/openfoam_cfd/README.md) —— 开源 CFD 标准软件 `OpenFOAM` 三维瞬态流体仿真接入**
   - `OpenFOAM v1912` 标准不可压缩 Navier-Stokes 求解器 `icoFoam` **自身源码零修改**，通过动态外部求解器插件 `libamgxFoamSolver.so`（实现标准 `LDU -> CSR` 转换与 OpenFOAM `normFactor` L1 归一化残差等价映射）调用 `RX 9070 XT` 上的常驻 `amgxsh.dll` 求解压力泊松方程；
   - 跑通 `64³`（`262,144` 六面体单元、`181` 万非零元）三维顶盖驱动方腔流（3D Lid-Driven Cavity）20 个时间步共 40 次 PISO 压力求解：全场三维速度矢量 `U` 与原生 CPU `GAMG` 相对 L2 误差 **`4.77 × 10⁻⁹`**，压力场 `p` 相对 L2 误差 **`5.94 × 10⁻⁶`**。

---

## 快速构建指南

### 1. Linux ROCm (`libamgxsh.so`)
适用于安装了 ROCm（`hipcc`、`hipblas`、`hipsparse`、`hipsolver`、`hiprand`、`rocthrust`、`hipcub`）的 AMD Radeon / Instinct 或海光 DCU Linux 环境：

```bash
# 默认架构 gfx1201，可通过 -DAMGX_HIP_ARCHITECTURES=gfx90a / gfx1100 等覆盖
ROCM_PATH=/opt/rocm bash scripts/build_hip_linux.sh build-hip -DAMGX_HIP_ARCHITECTURES=gfx1201
```

### 2. Windows 11 + ROCm SDK + MSVC (`amgxsh.dll`)
使用 ROCm Clang-HIP（MSVC ABI）配合 Ninja 响应文件（自动绕开 Windows 32KB 命令行长度限制）：

```bat
call "C:\Path\To\VC\Auxiliary\Build\vcvars64.bat"
set "ROCM=C:\Path\To\ROCm"
cmake -S . -B build-hip -G Ninja ^
  -DAMGX_BACKEND=HIP ^
  -DAMGX_HIP_ARCHITECTURES=gfx1201 ^
  -DAMGX_ROCM_ROOT="%ROCM%" ^
  -DCMAKE_NO_MPI=ON ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER="%ROCM%/lib/llvm/bin/clang.exe" ^
  -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe"
cmake --build build-hip --parallel 12 --target amgxsh amgx_capi amgx_tests_launcher
```

### 3. NVIDIA CUDA 原版后端 (`libamgxsh.so`)
同一份代码树完整保留原生 CUDA 构建支持：

```bash
cmake -S . -B build-cuda -G Ninja \
  -DAMGX_BACKEND=CUDA -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_CUDA_ARCHITECTURES=90;120;121"
cmake --build build-cuda --parallel 12 --target amgxsh amgx_capi amgx_tests_launcher
```

---

## 移植架构与工程复盘

- **核心移植架构**：保留上游全部 607 个 `.cu / .h / .inl` 原文件名不变，通过 [`include/amgx_hip_compat.h`](include/amgx_hip_compat.h) 前置兼容头、[`include/sm_utils.inl`](include/sm_utils.inl) PTX/Warp 原语映射（原生支持 `gfx1201` Wave32 并兼容 Wave64 逻辑 32-lane 分组）以及 `hipSPARSE / hipBLAS / hipSOLVER / hipRAND` 桥接层实现最小侵入双后端同源共存。
- **深度踩坑与上游 Bug 修复全记录**：移植与单测对账过程中定位并解决的 **7 大跨平台底层陷阱**（如 `rocThrust ::thrust` 与 `amgx::thrust` 双向死锁、`HIP_vector_type` 逐分量向量乘法污染复数算术、Windows 32KB 命令行爆炸、`System32` 旧版 runtime 抢占等）以及顺手修复的 **5 处英伟达 AMGX 上游原厂 Bug**（含 `CUDA 13` CCCL 空内核启动、CSR 行长归约 `&arg + 1` 越界 UB、外部对角元 Gauss-Seidel 漏减残差、复数 GMRES 非共轭点积与平面旋转失相等），详见 **[`DevHistory.md`](DevHistory.md)**。
- 上游原始说明文档保留于 [`README_UPSTREAM_NVIDIA.md`](README_UPSTREAM_NVIDIA.md)，遵循上游 **BSD-3-Clause** 开源许可（见 [`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt)）。
