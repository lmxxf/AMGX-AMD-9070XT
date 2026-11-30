<p align="center">
  <img src="doc/logo-banner.svg" alt="AMGX on AMD ROCm / HIP" width="860"/>
</p>

<p align="center">
  <a href="README.md"><b>English</b></a> · <a href="README_zh-CN.md"><b>简体中文</b></a>
</p>

# AMGX on AMD ROCm / HIP (`RX 9070 XT` & Cross-Platform Dual-Backend Port)

将英伟达官方工业级 GPU 代数多重网格求解器库 **[`NVIDIA/AMGX`](https://github.com/NVIDIA/AMGX)（605 个核心代码文件、188,069 行 C++/CUDA 代码，BSD-3-Clause）** 完整同源移植并针对 RDNA4 深度调优至 **AMD ROCm / HIP**（核心兼容、桥接与性能调优总计仅新增 **`2,123` 行**，原版代码复用率 **`99.87%`**）。

已在 **AMD Radeon RX 9070 XT (`gfx1201`) + Linux ROCm 10.2 (Ubuntu 24.04 / WSL2 `librocdxg`) 及 Windows ROCm 10.2** 真机完整跑通，同时保留 **NVIDIA CUDA 13.0 (`DGX Spark GB10 sm_121`)** 双后端同源构建支持。在百万自由度（`100³`、`694` 万非零元）全双精度 `FP64` 与复数 `dZZI` Helmholtz 求解中，**消费级 `RX 9070 XT`（WSL2 Linux）全线反超英伟达 `DGX Spark GB10`（快 `1.26× ～ 1.82×`）**，解向量保持 `10⁻¹⁶` 机器精度一致。

在最新 [AMD `ROCm 10.2` 官方 CUDA 兼容 API 支持总表](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/reference/supported_apis.html) 中，`cuBLAS`、`cuSPARSE`、`cuSOLVER` 直至 `cuTENSOR` 均有官方兼容层，唯独 **`AMGX` 长期缺席**（早先迁移指南表中也一直标为 `N/A`）——尽管存在 `rocALUTION` 或 `Ginkgo`，但它们的 C 接口与 JSON 配置文件格式与 `AMGX` 不兼容。本仓库提供 **`include/amgx_c.h` 标准 C API 与全套 JSON 配置 100% 原位二进制兼容** 的 `libamgxsh.so`（Linux）与 `amgxsh.dll`（Windows），并提供 **`OpenFOAM`、`PETSc`、`pyamgx` 三大开源工业/科学软件的一键套件与工程链接指南**（无 git submodule、无跨进程守护进程）。

---

## 一、仓库目录结构导览

初次克隆本仓库时，可按 **“新增一键生态与移植层”** 和 **“上游英伟达原厂求解器源码”** 两块阅读目录：

```text
AMGX-AMD-9070XT/
├── CMakeLists.txt                # 双后端构建总入口（AMGX_BACKEND=HIP 或 CUDA，保留 .cu 原名传 -x hip）
├── DevHistory.md                 # 【新增】完整移植工程复盘：代码复用率明细、8 大跨平台暗雷、5 处原厂 Bug 与 4 项性能手术
├── scripts/                      # 【新增】跨平台一键编译脚本
│   ├── build_hip_linux.sh        #   ├─ Linux / WSL2 ROCm 一键编译安装脚本（支持自动探测本机 gfx 架构）
│   └── remote_build_9070xt.py    #   └─ Windows 11 Clang-HIP + MSVC 构建驱动脚本
├── ecosystem/                    # 【新增】三大开源工业/科学软件 Linux 一键安装、桥接源码与三维算例对账
│   ├── openfoam_cfd/             #   ├─ OpenFOAM 同进程插件源码 (plugin/amgxFoamSolver.C) 与 64³ 三维方腔流演示
│   ├── petsc/                    #   ├─ PETSc v3.21.6 去 nvcc 绑定补丁 (patches/) 与原生 -pc_type amgx 三维泊松对账
│   ├── pyamgx/                   #   ├─ 官方 Python 绑定零改源码构建与 80³ 强各向异性三维热传导 (22.09x 提速) 演示
│   └── ev_battery_cooling/       #   └─ 【可视化工业算例】108 万网格新能源汽车电池包蛇形水冷板三维热流耦合仿真与四宫格高清热像图
├── benchmarks/                   # 【新增】双机（RX 9070 XT vs DGX Spark GB10）对比评测套件
│   └── cross_gpu_benchmark/      #   └─ 166 项原厂单测对账与 32³~100³ 百万行 FP64 / 复数 dZZI 基准脚本及原始 JSON
│
├── include/                      # 核心公共头文件与设备端模板
│   ├── amgx_c.h                  #   ├─ 对外暴露的标准纯 C 语言 API（外部软件唯一需要包含的接口头文件）
│   ├── amgx_hip_compat.h         #   ├─ 【新增】472 行 HIP<->CUDA 运行时映射头与独立无向量运算符污染的复数 POD 结构体
│   └── sm_utils.inl              #   └─ 全仓唯一内联汇编收口文件（PTX 位操作替换及 Wave32 / Wave64 线程束洗牌兼容）
├── src/                          # 上游 AMGX 18.8 万行核心求解器实现（605 个源文件，其中 531 个一字未动）
│   ├── amgx_cusparse.cu          #   ├─ 稀疏矩阵算子封装（已针对 ROCm 升级 CSR_ALG2、持久工作区与 32K 行自研核分流）
│   ├── amgx_cublas.cu            #   ├─ 稠密 BLAS 封装（含专用 DevicePointerBlas 链式设备指针句柄）
│   ├── amgx_cusolverDn.cu        #   ├─ 最粗网格层稠密 LU 分解封装（cuSOLVER / hipSOLVER）
│   ├── global_thread_handle.cu   #   ├─ 全局线程与内存池管理（含默认异步显存池 ReleaseThreshold 保留策略）
│   ├── aggregation/              #   ├─ 代数多重网格：聚合型（Aggregation）两两配对粗化器与层级构造
│   ├── classical/                #   ├─ 代数多重网格：经典型（Classical Ruge-Stüben / PMIS）粗化与插值算子
│   ├── cycles/                   #   ├─ 多重网格循环调度（V-Cycle / W-Cycle / F-Cycle）
│   ├── solvers/                  #   ├─ 外层 Krylov 求解器（PCG / FGMRES / GMRES / BiCGSTAB）与平滑器（Jacobi / 多色 GS / ILU）
│   ├── matrix_coloring/          #   ├─ 并行稀疏矩阵图着色算法
│   ├── eigensolvers/             #   ├─ 稀疏矩阵特征值求解器（Lanczos / Arnoldi / LOBPCG）
│   ├── distributed/              #   ├─ 多卡 MPI 分布式通信与光环交换（Halo Exchange）
│   ├── configs/                  #   ├─ 官方预置的数十套标准 JSON 求解器配置文件（如 FGMRES_AGGREGATION.json）
│   └── tests/                    #   └─ 原厂 60 个自包含单元测试源码（共注册 166 项测试实例）
├── examples/                     # 官方 C API 最小调用示例程序（如 amgx_capi.c）
└── external/rapidjson/           # 内置 JSON 配置解析器头文件库
```

---

## 二、从零编译指南（支持任意型号 AMD GPU 与双后端）

编译完成后的核心安装产物位于 `build-hip/install/`，仅包含两样标准件，所有上游软件均围绕它们链接：
- **头文件**：`build-hip/install/include/amgx_c.h`、`amgx_config.h`
- **共享库**：`build-hip/install/lib/libamgxsh.so`（Windows 下为 `amgxsh.dll`）

### 1. 环境准备：安装 ROCm 工具链（支持单卡精简安装）

需要 Ubuntu 22.04 / 24.04（原生 Linux 或 Windows 11 WSL2）、`cmake (>= 3.18)`、`ninja-build` 以及 ROCm 开发包（含 `amdclang++`、`hipblas`、`hipsparse`、`hipsolver`、`hiprand`、`rocthrust`）。

- **如果你已安装标准完整版 `/opt/rocm`**：直接跳到下一步编译即可。
- **如果你想节省磁盘（例如在 WSL2 下只装单张显卡架构包，总下载体积仅 ~688 MB）**：先查出显卡的 `gfx` 代号（见下表），把下方包名末尾的 `gfx1201` 换成你自己的代号即可：
  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential cmake ninja-build git python3 \
    amdrocm-llvm-dev10.2 amdrocm-runtime-dev10.2 amdrocm-core-sdk10.2 \
    amdrocm-blas-dev10.2 amdrocm-blas10.2-gfx1201 \
    amdrocm-sparse-dev10.2 amdrocm-sparse10.2-gfx1201 \
    amdrocm-solver-dev10.2 amdrocm-solver10.2-gfx1201 \
    amdrocm-rand-dev10.2 amdrocm-rand10.2-gfx1201
  ```

### 2. 编译到不同型号的 AMD 显卡

`scripts/build_hip_linux.sh` 会自动调用 `rocminfo` 检测当前机器上的 AMD GPU 架构代号；你也可以通过 `-DAMGX_HIP_ARCHITECTURES=...` 显式指定目标显卡（或用分号同时编入多代显卡）：

| 显卡系列与常见型号 | 硬件线程束 | `AMGX_HIP_ARCHITECTURES` 代号 | 状态说明 |
| :--- | :--- | :--- | :--- |
| **Radeon RX 9070 XT / 9070** (RDNA 4) | Wave32 | **`gfx1201`** | 主力真机全量验证（WSL2 Linux & Windows） |
| **Radeon RX 7900 XTX / XT / W7900** (RDNA 3) | Wave32 | **`gfx1100`** | 同属 Wave32，直接传参构建 |
| **Ryzen AI Max+ 395 / Radeon 8060S** (Strix Halo) | Wave32 | **`gfx1151`** | 统一内存 APU，直接传参构建 |
| **Radeon RX 6900 XT / 6800 XT** (RDNA 2) | Wave32 | **`gfx1030`** | 同属 Wave32，直接传参构建 |
| **Instinct MI210 / MI250 / MI250X** (CDNA 2) | Wave64 | **`gfx90a`** | `include/sm_utils.inl` 已内置 Wave64 双半波逻辑隔离（代码级兼容） |
| **Instinct MI300X / MI300A** (CDNA 3) | Wave64 | **`gfx942`** | `include/sm_utils.inl` 已内置 Wave64 双半波逻辑隔离（代码级兼容） |

> 不确定代号时，可在终端运行：`rocminfo | grep -oE 'gfx[0-9a-z]{3,}' | head -n 1`

**方式 A：使用封装脚本一键编译并安装（推荐）**
```bash
git clone https://github.com/lmxxf/AMGX-AMD-9070XT.git
cd AMGX-AMD-9070XT

# 1) 自动检测本机 AMD 显卡并编译安装到 ./build-hip/install：
bash scripts/build_hip_linux.sh build-hip -DAMGX_BUILD_CORE_TESTS=ON

# 2) 或者显式指定其他 AMD 显卡（以 RX 7900 XTX gfx1100 为例）：
bash scripts/build_hip_linux.sh build-hip -DAMGX_HIP_ARCHITECTURES=gfx1100 -DAMGX_BUILD_CORE_TESTS=ON

# 3) 或者一次性打出支持多代显卡的通用二进制包：
bash scripts/build_hip_linux.sh build-hip "-DAMGX_HIP_ARCHITECTURES=gfx1030;gfx1100;gfx1201;gfx90a;gfx942"

# 运行原厂冒烟单测验证（输出 14 / 14 PASSED 即健康可用）：
./build-hip/src/amgx_tests_launcher
```

**方式 B：直接使用原生 CMake 手动配置与编译**

如果你需要将 AMGX 嵌入自己的构建流水线，底层等价的原生 CMake 命令如下（全仓 `.cu` 源文件无需改后缀，CMake 会自动向 `amdclang++` 传递 `-x hip` 与 `-include include/amgx_hip_compat.h`）：
```bash
export ROCM_PATH=/opt/rocm   # 若为分包安装则为 /opt/rocm/core-10.2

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

## 三、如何将 `libamgxsh.so` 链接到三大开源工业/科学软件

设编译安装好的路径为 `export AMGX_DIR=/绝对路径/AMGX-AMD-9070XT/build-hip/install`，ROCm 路径为 `export ROCM_PATH=/opt/rocm`（或 `/opt/rocm/core-10.2`）。

本仓库在 `ecosystem/` 下同时提供了 **零手工配置的一键验证脚本** 和可复用到你自有项目的插件/补丁：

| 上游开源软件 | 领域定位 | 本仓一键自动安装构建 | 一键运行三维 PDE / CFD 对账演示 |
| :--- | :--- | :--- | :--- |
| **1. [`OpenFOAM`](ecosystem/openfoam_cfd/README.md)** | 开源流体力学（CFD）求解器 | `bash ecosystem/openfoam_cfd/install_linux.sh` | `bash ecosystem/openfoam_cfd/run_demo_linux.sh` |
| **2. [`PETSc`](ecosystem/petsc/README.md)** | 科学计算与多物理场有限元底座 | `bash ecosystem/petsc/install_linux.sh` | `bash ecosystem/petsc/run_demo_linux.sh` |
| **3. [`pyamgx`](ecosystem/pyamgx/README.md)** | 官方 Python / SciPy 稀疏求解接口 | `bash ecosystem/pyamgx/install_linux.sh` | `bash ecosystem/pyamgx/run_demo_linux.sh` |
| **4. [`新能源汽车电池液冷板`](ecosystem/ev_battery_cooling/README.md)** | **108 万网格三维蛇形水道热流耦合仿真（跑完自动生成四宫格热像流场大图）** | `bash ecosystem/ev_battery_cooling/install_linux.sh` | `bash ecosystem/ev_battery_cooling/run_demo_linux.sh` |

<p align="center">
  <img src="ecosystem/ev_battery_cooling/results/ev_battery_cooling_dashboard.png" alt="RX 9070 XT 108万网格新能源汽车快充液冷板三维热流仿真看板" width="880"/>
</p>

下面分别说明 **如何把它们链接进你自己的现有工程与真实算例**：

### 1. 与 `OpenFOAM` 链接（同进程动态库插件，不改 OpenFOAM 源码）

- **链接架构**：OpenFOAM 的 `icoFoam`、`pisoFoam`、`simpleFoam` 等标准求解器**无需重新编译**，通过运行时动态加载插件库完成同进程调用：
  ```text
  icoFoam / simpleFoam  ──dlopen──▶  libamgxFoamSolver.so  ──链接──▶  libamgxsh.so  ──▶  ROCm GPU
  ```
- **第 1 步：编译桥接插件 `libamgxFoamSolver.so`**
  本仓插件源码位于 `ecosystem/openfoam_cfd/plugin/`（其 `Make/options` 通过 `-I$(AMGX_DIR)/include -L$(AMGX_DIR)/lib -Wl,-rpath,$(AMGX_DIR)/lib -lamgxsh` 直接链接 AMGX C API）。在你激活了 OpenFOAM 环境（`source /path/to/OpenFOAM/etc/bashrc`）后直接执行：
  ```bash
  export AMGX_DIR=/绝对路径/AMGX-AMD-9070XT/build-hip/install
  export AMGX_FOAM_LIBBIN=$FOAM_USER_LIBBIN
  cd ecosystem/openfoam_cfd/plugin && wmake libso
  ```
  （注：Ubuntu 24.04 apt 版 `openfoam` 用户直接运行 `bash ecosystem/openfoam_cfd/install_linux.sh` 即可自动拉取匹配的头文件并编出 `ecosystem/openfoam_cfd/lib/libamgxFoamSolver.so`。）
- **第 2 步：在你自己的 OpenFOAM 算例中启用 GPU 压力求解**
  只需改动算例目录下两个字典文件，其余网格与边界文件不动：
  1. 在 `system/controlDict` 末尾添加一行加载插件：
     ```foam
     libs ("libamgxFoamSolver.so");
     ```
  2. 在 `system/fvSolution` 中把压力项 `p`（或 `p_rgh`）的 `solver` 改为 `AMGX`：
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
  3. 指定 AMGX 算法 JSON 配置文件并运行任意求解器（插件会自动跨 PISO/时间步缓存稀疏拓扑，避免重复建树）：
     ```bash
     export LD_LIBRARY_PATH="$AMGX_FOAM_LIBBIN:$AMGX_DIR/lib:$ROCM_PATH/lib:$LD_LIBRARY_PATH"
     export AMGX_FOAM_CONFIG=/绝对路径/AMGX-AMD-9070XT/ecosystem/openfoam_cfd/config/amgx.json
     icoFoam -case /你的算例目录
     ```

### 2. 与 `PETSc` 链接（解除上游 `nvcc` 限制，原生启用 `-pc_type amgx`）

- **为什么默认连不上**：上游 PETSc 的 `config/BuildSystem/config/packages/amgx.py` 硬编码检查了 `nvcc`（CUDA 编译器），导致纯 AMD ROCm 机器配置 `--with-amgx-dir` 时直接报错退出。
- **第 1 步：给 PETSc 打上两文件轻量补丁并链接 `libamgxsh.so`**
  本仓提供的补丁 [`ecosystem/petsc/patches/petsc-v3.21.6-rocm-amgx.patch`](ecosystem/petsc/patches/petsc-v3.21.6-rocm-amgx.patch) 仅移除 `amgx.py` 对 CUDA 的硬绑定并适配 `amgx.cxx` 的 HIP 设备查询，保留标准主机 `AIJ/Vec` 到 GPU `PCAMGX` 通道：
  ```bash
  git clone --depth 1 --branch v3.21.6 https://gitlab.com/petsc/petsc.git
  cd petsc
  git apply /绝对路径/AMGX-AMD-9070XT/ecosystem/petsc/patches/petsc-v3.21.6-rocm-amgx.patch

  export AMGX_DIR=/绝对路径/AMGX-AMD-9070XT/build-hip/install
  export ROCM_PATH=/opt/rocm

  python3 ./configure --prefix=/你的安装路径/petsc-amgx \
    --with-debugging=0 --with-mpi=1 --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 \
    --with-cuda=0 --with-hip=0 \
    --with-amgx-dir="$AMGX_DIR" \
    --with-blaslapack-lib=-lopenblas \
    'CXXFLAGS=-std=c++17' \
    "LDFLAGS=-Wl,-rpath,$AMGX_DIR/lib -Wl,-rpath,$ROCM_PATH/lib"

  make -j$(nproc) all && make install
  ```
- **第 2 步：编译与运行你自己的 PETSc C / C++ 程序**
  你的业务代码无需写任何 AMGX 头文件，按标准 PETSc `KSP` 程序正常链接 `libpetsc.so`，运行时传 `-pc_type amgx` 即自动切上 AMD GPU：
  ```bash
  export PKG_CONFIG_PATH="/你的安装路径/petsc-amgx/lib/pkgconfig:$PKG_CONFIG_PATH"
  mpicc -O2 my_solver.c $(pkg-config --cflags --libs PETSc) -Wl,-rpath,/你的安装路径/petsc-amgx/lib -o my_solver

  # 运行时零改代码切换 GPU 代数多重网格预条件器：
  ./my_solver -ksp_type fgmres -pc_type amgx -ksp_rtol 1e-8
  ```

### 3. 与 Python / SciPy (`pyamgx`) 链接（上游绑定零修改直连）

- **第 1 步：把官方 `shwina/pyamgx` 编译链接到 `libamgxsh.so`**
  上游 `pyamgx` 只通过 Cython 调标准 `amgx_c.h` 接口，不需要安装 `CuPy`，直接通过环境变量指定头文件、库路径与 `rpath` 即可编进任意 Python 虚拟环境：
  ```bash
  export AMGX_DIR=/绝对路径/AMGX-AMD-9070XT/build-hip/install
  export AMGX_BUILD_DIR="$AMGX_DIR"
  export LDFLAGS="-Wl,-rpath,$AMGX_DIR/lib -Wl,-rpath,$ROCM_PATH/lib"

  pip install numpy scipy cython
  pip install --no-build-isolation git+https://github.com/shwina/pyamgx.git
  ```
- **第 2 步：在 Python 中直接把 `scipy.sparse.csr_matrix` 扔上 AMD GPU 求解**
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

  # 假设 A_csr 是任意 scipy.sparse.csr_matrix (float64)，rhs 是 numpy 数组：
  A_gpu.upload_CSR(A_csr)
  b_gpu.upload(rhs)
  x_gpu.upload(np.zeros_like(rhs))

  solver.setup(A_gpu)
  solver.solve(b_gpu, x_gpu)
  solution = x_gpu.download()   # 拉回 numpy 解向量
  ```

### 4. 在你自己的自研 C / C++ 求解器中直接链接 `libamgxsh.so`

任何自研 C/C++ 有限元或流体代码只需 `#include <amgx_c.h>`（纯 C ABI，无需用 `hipcc` 编译你的主程序，普通 `gcc / g++` 即可直接链接）：
```bash
g++ -O3 my_cfd_app.cpp \
  -I"$AMGX_DIR/include" \
  -L"$AMGX_DIR/lib" -Wl,-rpath,"$AMGX_DIR/lib" -Wl,-rpath,"$ROCM_PATH/lib" \
  -lamgxsh -o my_cfd_app
```
若使用 CMake：
```cmake
target_include_directories(my_cfd_app PRIVATE "${AMGX_DIR}/include")
target_link_libraries(my_cfd_app PRIVATE "${AMGX_DIR}/lib/libamgxsh.so")
set_target_properties(my_cfd_app PROPERTIES BUILD_RPATH "${AMGX_DIR}/lib;${ROCM_PATH}/lib")
```

---

## 四、核心验证战果总览

### 1. 三大真实上游生态软件（WSL2 Linux 原生进程内直连 `libamgxsh.so`）
1. **`OpenFOAM` 三维瞬态不可压缩流体仿真（[`ecosystem/openfoam_cfd/`](ecosystem/openfoam_cfd/README.md)）**
   - 标准 `icoFoam` 求解器**源码零修改**，在进程内加载 `libamgxFoamSolver.so -> libamgxsh.so` 求解压力泊松方程（智能缓存 LDU→CSR 槽位与跨 PISO 步矩阵结构：`setup: 1, resetup: 19, rhs_only: 20`）；
   - `64³`（`262,144` 六面体单元、`181` 万非零元）三维顶盖驱动方腔流 20 个时间步（40 次压力求解）：热路径调优后 40 次纯压力求解耗时 **`3.11 s`**（优于同机原生 CPU `GAMG` 的 `4.84 s`，快 **`1.56×`**），全场三维速度 `U` 相对 L2 误差 **`4.77 × 10⁻⁹`**，压力场 `p` 相对 L2 误差 **`5.94 × 10⁻⁶`**。
2. **`PETSc` 无 CUDA 纯 ROCm 原生 `-pc_type amgx`（[`ecosystem/petsc/`](ecosystem/petsc/README.md)）**
   - 仅用两处轻量构建补丁解除上游 PETSc `amgx.py` 对 `nvcc` 的硬绑定，使 `PETSc v3.21.6` 在纯 AMD ROCm Linux 环境下原生启用 `--with-amgx-dir` 与命令行 **`-ksp_type fgmres -pc_type amgx`**；
   - `64³`（`262,144` 自由度）三维非均匀源项泊松方程：热路径调优后 GPU `-pc_type amgx` 稳态求解中位数 **`101.32 ms`**（优于单线程 CPU `-pc_type gamg` 的 `151.51 ms`，**`1.50×`**），两解相对 L2 差异 **`1.06 × 10⁻¹⁰`**。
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

## 五、其他平台构建入口（Windows ROCm / NVIDIA CUDA）

- **Windows 11 + ROCm Clang-HIP + MSVC (`amgxsh.dll`)**：见 [`scripts/README.md`](scripts/README.md) 与 [`scripts/remote_build_9070xt.py`](scripts/remote_build_9070xt.py)。
- **NVIDIA CUDA 原生后端 (`libamgxsh.so`)**：
  ```bash
  cmake -S . -B build-cuda -G Ninja -DAMGX_BACKEND=CUDA -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=90;120;121"
  cmake --build build-cuda --parallel 12 --target amgxsh amgx_capi amgx_tests_launcher
  ```
- **完整移植工程复盘（代码复用率明细、8 大跨平台暗雷、修复的 5 处英伟达原厂 Bug 与 WSL2 四大热路径调优）**：详见 **[`DevHistory.md`](DevHistory.md)**。
- 上游原始文档见 [`README_UPSTREAM_NVIDIA.md`](README_UPSTREAM_NVIDIA.md)，遵循 **BSD-3-Clause** 开源许可（[`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt)）。
