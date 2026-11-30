# AMGX (188,694 行) 跨架构同源移植至 AMD ROCm / HIP 完整工程复盘 (`DevHistory.md`)

**日期**：2026-11-30 凌晨 (`00:45 ～ 03:25`)  
**硬件对照环境**：
- **主控与黄金基准机**：`NVIDIA DGX Spark` (`GB10`, `sm_121`, ARM64 Linux, CUDA 13.0, 128GB LPDDR5x)
- **ROCm 移植靶机**：`AMD Radeon RX 9070 XT` (`gfx1201` RDNA4, 16GB GDDR6 + 48GB RAM, Windows 11 + ROCm 10.2 Clang-HIP + MSVC 2022)

---

## 1. 移植前静态解剖（X 光摸底：为什么 18.8 万行老代码不必逐文件手改？）

面对一个维护了 15 年（2011–2026）、在 AMD 官方迁移文档中被标为 `N/A` 的大型工业 C++/CUDA 模板库，盲目跑自动 `hipify` 或拆给一堆 Agent 乱改公共头文件必将引发灾难性的合并冲突与破坏上游兼容。

动手前首先用 50 行 Python 脚本对上游源码（排除 `external/rapidjson` 后共 **`607` 个文件、`188,694` 行**：`.cu` `116,605` 行、`.h` `54,280` 行、`.inl` `12,352` 行、`.c` `4,861` 行、CMake `596` 行）做全量特征扫描，摸清真实边界：

1. **零 Tensor Core 耦合**：`wmma` / `mma.sync` 出现 **`0` 次**，`cooperative_groups` **`0` 次**，`cub::` 仅 **`1` 次**，纹理对象仅 **`1` 个文件 `6` 处**（`include/cusp/detail/device/texture.h`）。
2. **内联 PTX 汇编高度收口**：全仓 `18.8` 万行里，`asm(...)` 内联 PTX 汇编总共只出现在 **`1` 个文件（`include/sm_utils.inl`）的 `5` 个三行工具函数** 中（`bfe`、`bfind(int)`、`bfind(unsigned long long)`、`lane_id`、`lane_mask_lt`）。
3. **Warp 原语高度集中**：`__shfl*`（`46` 处）与 `__ballot/__any/__all`（`11` 处）共 `57` 处中，有 **`51` 处封装在同一个 `include/sm_utils.inl`**，外部散落仅 4 个文件共 6 处。
4. **三大闭源数学库有独立隔离层**：`cusparse`（`378` 处，集中在 `amgx_cusparse.cu` 与 `csr_multiply.cu`）、`cublas`（`354` 处，集中在 `amgx_cublas.cu`）、`cusolver`（`128` 处，集中在 `amgx_cusolverDn.cu` 与 `em.cu`）；其余 `2,213` 处 `thrust::` 调用可由 ROCm 官方 `rocThrust` 承接。

### 架构核心决策：保留 `.cu` 原文件名 + 前置注入兼容头 + 两轮三路正交 `git worktree`
- **不重命名 607 个 `.cu` 文件**：Clang-HIP 支持对 `.cu` 源文件传 `-x hip` 直接按 HIP C++ 编译。保持原文件名不变使 `git diff` 极度干净，且完整保留默认 CUDA 构建能力（同源双后端）。
- **两轮 3 路正交 `git worktree` 零冲突调度**：
  - **第一战役（`00:50 ～ 01:02`，12 分钟并行拆骨）**：提前将 `amd9070` 上的真实 `ROCm 10.2` 官方头文件拉回本地只读字典目录 `/tmp/rocm102_win_headers/` 严禁工蜂盲猜枚举，切出 3 个严格规定文件白名单的独立 `worktree`：
    - `drone1-math-libs`（`13` 个文件）：完成 `cuSPARSE / cuBLAS / cuSOLVER` $\rightarrow$ `hipSPARSE / hipBLAS / hipSOLVER` 桥接；
    - `drone2-runtime-kernels`（`36` 个文件）：编写 `include/amgx_hip_compat.h`，移植 PTX 位操作、逻辑 Warp32/Wave64 原语、纹理与 `__CUDA_ARCH__` 门禁；
    - `drone3-build-golden`（`27` 个文件）：改造 4 个 `CMakeLists.txt`、编写增量同步远程构建脚本 `scripts/remote_build_9070xt.py`，并在本机 `DGX Spark` 编译原版提取 `32³` 黄金基准。
    - **合流结果**：三路修改文件交集 `set()`（**0 冲突**），`01:35` 在 `amd9070` 真机编出 `122 MB` 的 `amgxsh.dll`、`amgx_capi.exe` 与 `amgx_tests_launcher.exe`，`01:39` 首次上电求解 `32³` 泊松 8 层 AMG 10 步残差与 CUDA 逐位一致（`9.384372e-05`）。
  - **第二战役（`01:48 ～ 03:12`，终极单测清零与三大生态验证）**：再次切出 3 个零交集 `worktree`（`drone-utest-benchmark` `140` 文件、`drone-ecosystem-pyamgx` `70` 文件、`drone-ecosystem-openfoam` `41` 文件，交集再次为 `set()`），完成 `166` 项原厂单测对账、`100³` 百万行双机 Benchmark、`pyamgx` 与 `OpenFOAM` 3D 流体仿真落地。

---

## 2. 实战踩坑录：移植过程中拔掉的 7 大跨平台底层暗雷

### 暗雷 1：`rocThrust` 全局 `::thrust` 与 AMGX `amgx::thrust` 的命名空间双向死锁
- **现场报错**：
  - 若保留原版编译宏 `-DTHRUST_CUB_WRAPPED_NAMESPACE=amgx`，ROCm 10.2 的 `include/thrust/detail/type_traits.h:276` 报错：`error: no member named 'thrust' in the global namespace`（因 AMD `rocThrust` 内部硬编码了全局限定符 `::thrust::detail::larger_type`，一旦把 `thrust` 包进 `amgx::thrust`，全局 `::thrust` 消失导致系统头自爆）；
  - 若去掉该宏，AMGX 源码 `include/cusp/memory.h:16` 与 `include/vector_thrust_allocator.h:35` 报错：`no template named 'device_ptr' in namespace 'amgx::thrust'`（因英伟达源码硬编码了 `amgx::thrust::*`）；
  - 若简单写命名空间别名 `namespace amgx { namespace thrust = ::thrust; }`，又会在 `include/global_thread_handle.h:225` 触发 `error: redefinition of 'thrust' as different kind of symbol`（C++ 标准禁止重新打开 `namespace alias` 往里塞子命名空间 `global_thread_handle`）。
- **根治方案**：去掉 `THRUST_CUB_WRAPPED_NAMESPACE` 让 `rocThrust` 保持在全局 `::thrust`，在 `include/amgx_hip_compat.h` 中使用**真正的开放命名空间加 `using namespace` 导入**：
  ```cpp
  namespace thrust {}
  namespace amgx { namespace thrust { using namespace ::thrust; } }
  ```
  同时在 `include/global_thread_handle.h` 向全局 `::thrust` 同步暴露 `global_thread_handle`，两头硬编码同时满足。

### 暗雷 2：`nvcc` 隐式注入 `<cuda_runtime.h>` 惯坏的漏写头文件与纯 C 宏缺失
- **现场报错**：`include/async_event.h:18`、`src/device_properties.cu:17`、`include/memory_info.h:16` 大面积报 `unknown type name 'cudaStream_t' / 'cudaError_t'`；纯 `.c` 示例报 `Must define exactly one of __HIP_PLATFORM_AMD__ or __HIP_PLATFORM_NVIDIA__`。
- **根因与方案**：`nvcc` 编译 `.cu` 时会自动隐式前置包含 `<cuda_runtime.h>`，原厂大量头文件根本没写 `#include`，而 Clang `-x hip` 只隐式包含 `<hip/hip_runtime.h>`。在 `CMakeLists.txt` 的 HIP 分支对 CXX 编译单元统一加上 `-include ${CMAKE_CURRENT_SOURCE_DIR}/include/amgx_hip_compat.h` 并定义 `__HIP_PLATFORM_AMD__=1`，零侵入对齐 `nvcc` 预处理模型。

### 暗雷 3（最凶险数值雷）：ROCm `hipComplex` 底层 `HIP_vector_type` 的逐分量向量乘除污染复数算术
- **现场报错**：`src/blas.cu:83`、`src/eigensolvers/eigensolver.cu:338`、`src/solvers/gmres_solver.cu:336` 报 `use of overloaded operator '*' / '/' is ambiguous (with operand types 'hipDoubleComplex' (aka 'HIP_vector_type<double, 2>'))`。
- **深层机制**：在 CUDA 中，`cuComplex`（`float2`）是无任何内置算术运算符的纯 C 结构体，因此 AMGX 在 `include/amgx_types/math.h` 中自定义了复数乘除法 `(ac - bd, ad + bc)`。而在 ROCm 中，`hipComplex` 是 `HIP_vector_type<float, 2>`，类内自带 `friend operator*(HIP_vector_type, const HIP_vector_type&)` **SIMD 逐分量向量乘法 `(ac, bd)`**！这不仅在包含 `math.h` 的地方造成按值 vs 按常量引用的重载歧义，更可怕的是**一旦某处漏引 `math.h`，编译器会静默调用向量逐元素相乘把复数代数彻底算错**。
- **根治方案**：在 `include/amgx_hip_compat.h` 中绝不将 `cuComplex` / `cuDoubleComplex` 宏定义为 `hipComplex`，而是定义为内存布局 100% 逐字节全等（通过 `static_assert` 校验 `sizeof` 与 `alignof`）、但**不带任何内置运算符且禁止隐式转换为 `hipComplex`** 的独立 POD 结构体 `amgx_hip_cuComplex { float x, y; }` 与 `amgx_hip_cuDoubleComplex { double x, y; }`，仅在 `hipBLAS / hipSOLVER / hipSPARSE` 库调用边界做受控指针转换，从物理上彻底阻断 SIMD 向量运算符污染。

### 暗雷 4：`hipSPARSE` Generic `SpGEMM` 双缓冲工作流与枚举演进差异
- **机制差异**：CUDA 12+ 的 `cusparseSpGEMM` 使用了 `estimateMemory` 三步路径及旧名 `CUSPARSE_CSRMV_ALG1/2`；查阅目标机 ROCm 10.2 真实 `hipsparse` 头文件确认：HIP 端需走标准 `workEstimation -> compute -> copy` 双缓冲工作流、`SpMV/SpMM` 显式接入 `preprocess`，且枚举在 ROCm 10.2 中统一为 `HIPSPARSE_SPMV_CSR_ALG1/2`；`cuSOLVER` 多右端项 LU 与设备端 `info` 指针所有权也在 `amgx_cusolverDn.cu` 与 `em.cu` 中对齐 `hipsolverDn*` 契约。

### 暗雷 5：Windows `cmd` 32KB 命令行长度爆炸与 65,535 导出符号上限
- **机制与方案**：AMGX 核心目标包含 150+ 个深路径 `.cu.obj`，Windows 下直接拼接链接命令必然突破 `32,767` 字符上限报错。在 `CMakeLists.txt` 强制启用 `CMAKE_NINJA_FORCE_RESPONSE_FILE=1` 走 `@rsp` 响应文件；同时保留原厂 `AMGX_API` 精确导出 C 接口（设备 pass `__HIP_DEVICE_COMPILE__` 下置空消除属性警告），避免开启 `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` 导致 C++ 模板实例化撑爆 PE 格式 `65,535` 导出符号上限。

### 暗雷 6：老内存池 `MemoryPool::allocate(0)` 零字节分配自爆（`pyamgx` 3×3 默认求解器阻塞根源）
- **机制与方案**：Linux CUDA 下默认启用异步内存池直通 `::cudaMallocAsync(ptr, 0, stream)`（原生将 0 字节视为合法空操作返回 `NULL`）；而在 Windows / 非原生异步池路径下，AMGX 回退至自研 `DeviceMemoryPool`，当 `hipSOLVER`（如 $2\times 2$ / $32\times 32$ 小稠密 LU `lwork=0`）或 `pyamgx` 3×3 单位阵请求 0 字节缓冲时，直接落入 `src/global_thread_handle.cu:125` 的 `FatalError("Allocating memory buffer of size 0!!!")`！在 `amgx::memory::cudaMallocHost / cudaMallocAsync / cudaFreeHost / cudaFreeAsync` 入口补齐标准零字节与空指针守卫（`ddf7d7a`）后，`pyamgx` Windows 全部 18 项非 CuPy 官方单测当场从 `9 passed / 9 failed` 翻为 **`18 / 18 PASSED`（`failures=0`）**。

### 暗雷 7：Windows `System32` 旧版 `amdhip64_7.dll` 抢占 `PATH` 混加载与静态/动态双链接单例分裂
- **机制与方案**：Windows 加载器搜索 `C:\Windows\System32` 的优先级高于 `PATH` 环境变量，导致进程混加载驱动内置旧 `amdhip64_7.dll` 与 SDK 新版 `hipblas.dll`；且原厂 `src/CMakeLists.txt` 让 `amgx_tests_launcher` 同时链接静态库 `amgx` 与动态库 `amgxsh` 造成两份 `MemoryManager` 单例。修正链接关系并在测试/评测入口显式绑定同一 SDK runtime 句柄后，400 次连续压力测试 **0 异常**。

---

## 3. 意外收获：顺手帮英伟达修复的 5 处 AMGX 上游原厂 Bug

在开启 `src/tests/*.cu` 全部 47 个自包含测试单元（`166` 个注册实例）及复数 `dZZI` Helmholtz 严格制造解验证时，我们在未修改的原版 CUDA 代码上抓获并一并修复了 **5 处上游原厂潜伏 Bug**（双后端同步受益）：

1. **`CUDA 13.0` CCCL `DeviceFor::Bulk` 空内核指针崩溃（`include/thrust_wrapper.h`）**：
   - 原版 AMGX 在 `DGX Spark`（`CUDA 13.0`）上跑全部 Classical AMG 配置均崩溃报 `cudaErrorInvalidDeviceFunction`。经 `compute-sanitizer` 与 `objdump` 反汇编定位，并非缺 `sm_121` cubin，而是 CUDA 13 CCCL 在共享库多编译单元下为 `thrust::sequence` 实例化发射了空内核指针！在 `CUDA >= 13` 下将 `thrust_wrapper::sequence` 替换为显式边界检查的 grid-stride kernel 后，GB10 上 5/5 官方配置全部恢复正常。
2. **CSR 行长归约 Functor 对形参做 `&arg + 1` 指针越界 UB（`src/matrix.cu`）**：
   - 原厂代码在 `transform_reduce` 的一元算子 `operator()(const IndexType &a)` 中竟直接用 `(&a)[1] - a` 偷读下一行偏移 `row_offsets[i+1]`！当现代 Thrust/rocThrust 将输入元素拷入寄存器局部临时变量传参时，`&a + 1` 直接读取相邻栈垃圾导致 `LowDegDeterminism` 卡死。改为 `counting_iterator` 按行号显式读取 `row_offsets[row + 1] - row_offsets[row]` 后，`LowDegDeterminism` 三种精度 3/3 全过。
3. **多色 Gauss-Seidel 平滑器漏减外部对角元残差（`src/solvers/multicolor_gauss_seidel_solver.cu`）**：
   - Warp/Subwarp 标量路径在矩阵对角元外置存储（`DIAG` prop）时，计算 `b - A*x` 只遍历了非对角 CSR 项而漏减了 `diatemp * x[i]`，导致迭代发散。补齐 `if (diag[i] < row_offsets[i] || diag[i] >= row_offsets[i + 1]) bmAx -= diatemp * x[i];` 后回归全绿。
4. **复数代数三重数学 Bug（`src/blas.cu` & `src/solvers/gmres_solver.cu`）**：
   - 原厂复数路径中：设备端共轭内积 `dotc` 误调了非共轭 `cublasCdotu/Zdotu`、GMRES Arnoldi 投影内积顺序颠倒、且复数 Givens 平面旋转 `PlaneRotation` 丢弃了相位共轭！修正 Hermitian 内积与幺正 Givens 旋转（1,004 组随机/边界测试最大消元与幺正误差 `8.88e-16`）后，`32³` 复数非对称不定 Helmholtz 方程在 CUDA 与 HIP 双机均精确收敛至制造解（双机全向量相对 L2 差 **`4.51e-16`**）。
5. **原厂单测自身越界与参考精度缺陷（`src/tests/capi_graceful_failure.cu` & `src/tests/norm_tests.cu`）**：
   - `capi_graceful_failure.cu` 误将整数偏移数组 `A.diag.raw()` 强转为浮点对角值数组上传；`norm_tests.cu` 用单精度 `float` 串行累加 10,000 项去校验 `1e-6` 容差的并行归约范数。修正后全部通过。

---

## 4. 关键提交链索引

- `5817471` — 导入上游 `NVIDIA/AMGX` 原始基准（BSD-3-Clause）
- `0a690ea` / `222d58a` / `9d338a9` — `hipSPARSE`、`hipBLAS`、`hipSOLVER` 双后端桥接层
- `8d0cdd2` / `658c71e` / `0931d66` / `cde0fc3` — `amgx_hip_compat.h`、PTX 位运算、逻辑 Warp32/Wave64 原语与架构分支
- `41737bf` — `DGX Spark` 初始黄金包与跨平台 HIP CMake + `@rsp` 响应文件构建
- `459ea7f` / `76a891a` — 独立复数 POD ABI 隔离、`hipRAND` 接入与增量远程构建，`amgxsh.dll` 真机首跑跑通
- `0468025` / `6fdc504` / `1bcf4bc` / `0090412` / `ddf7d7a` — 启用 166 项自包含单测、修复 5 处上游原厂 Bug、完成 `100³` 百万行及复数双机稳态 Benchmark、补齐零字节分配守卫
- `9538b2e` + 零字节守卫复验 — 上游 `pyamgx` 原位挂载、`18/18` Windows 非 CuPy 官方单测全绿与 `512,000` 自由度各向异性热传导 `22.32×` 提速验证
- `2e15e3c` — 初版 `OpenFOAM v1912` `icoFoam` 3D 方腔流验证（后于 `94a6b61` 彻底拆除临时 TCP 守护进程，升级为纯正 Linux 进程内直连 `libamgxsh.so`）
- `f02c91b` — 修复上游 `CMakeLists.txt` Linux 非 CUDA 分支 `CMAKE_CXX_FLAGS` 列表分号未转空格缺陷，在 WSL2 Ubuntu 24.04 + ROCm 10.2 (`librocdxg`) 原生编出 `libamgxsh.so`（`14/14` 核心单测全过）
- `53d0504` / `7777cd7` / `94a6b61` — 第三战役三路零冲突合流：完成 **`OpenFOAM`**（纯进程内 `libamgxFoamSolver.so`）、**`PETSc v3.21.6`**（解除 `nvcc` 硬绑定，无 CUDA 纯 ROCm 原生开启 `-pc_type amgx`）与 **`pyamgx`**（Linux 原生 `setup` 快 `2.04×`、`solve` `101.99 ms`）三大开源软件的 Linux 一键安装与运行套件。

---

## 5. 核心移植代码量与复用率精确账单（`git diff --numstat 5817471`）

- **上游 `AMGX` 核心代码基数**（排除自带的第三方头文件库 `external/rapidjson` 与文档）：**`605` 个源文件，共 `188,069` 行**；
- **原封不动零修改直接复用**：
  - **`536` 个文件一字未动**（`88.6%` 文件零触碰）；
  - 被修改的 `69` 个文件（`65` 个源码 + `4` 个 `CMakeLists.txt`）仅替换/删改原版 **`198` 行**，**原版代码行级复用率高达 `99.89%`（`187,871 / 188,069` 行）**；
- **核心移植与 RDNA4 深度调优总代码量（总计仅 `+1,911` 行，删改原版 `225` 行，原版代码行级复用率高达 `99.88%`）**：
  1. 新建底层运行时与独立复数 POD 兼容头 `include/amgx_hip_compat.h`：**`+472` 行**；
  2. 既有 `.cu/.h/.inl` 内双后端桥接、5 处英伟达原厂 Bug 修复与 RDNA4 / WSL2 四大热路径性能优化：**`+1,200` 行**（`-192` 行）；
  3. `4` 个 `CMakeLists.txt` 跨平台构建支持：**`+239` 行**（`-33` 行）。
- **外围验证与三大开源软件 Linux 原生接入套件**（166 项单测与百万行双机评测驱动、`OpenFOAM` 进程内插件、`PETSc` 无 CUDA 补丁与 KSP 演示、`pyamgx` 一键构建与 51.2 万网格三维热传导）：共 **`2,000+` 行**（验证与生态工程量超过移植本体）。

---

## 6. 第三战役补充：WSL2 Linux 原生 `ROCm 10.2` 直通与三大开源软件纯进程内直连 (`09:55 ～ 11:10`)

1. **按架构精简安装 WSL2 Linux ROCm 10.2（内置 `librocdxg.so`）**：
   - 针对宿主 C 盘空间限制，利用 `rocmradeon/apt/26.17` 按单卡架构拆包的特性，仅精准安装 `gfx1201` 架构包（`amdrocm-{llvm-dev,runtime-dev,ccl-dev,blas-dev,sparse-dev,solver-dev,rand-dev}10.2` 及对应 `*-gfx1201`），总下载量仅 **`688 MB`**，内置 `/opt/rocm/core-10.2/lib/librocdxg.so.1.1.0` 直接通过 `/dev/dxg` 原生直通识别 `AMD Radeon RX 9070 XT (gfx1201)`。
2. **暗雷 8：上游 `CMakeLists.txt` Linux 非 CUDA 分支列表分号注入 Bug**：
   - 原版 `CMakeLists.txt` 将 `string(REPLACE ";" " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")` 包在了 `CUDA` 分支内部，导致 Linux HIP 分支在 `set(CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS} -rdynamic -fPIC -fvisibility=default)` 后产生 CMake 分号列表 `-DRAPIDJSON_DEFINED;-rdynamic;...`——编译阶段污染宏定义，链接阶段被 `/bin/sh` 当作命令分隔符报错 `-rdynamic: not found`。将该替换提至公共路径（`f02c91b`）后，`176` 个目标在 Linux 下一次零错误编出 `libamgxsh.so`，核心单测 `14/14 PASSED`。
3. **彻底拆除临时 TCP 守护进程，统一封装三大开源软件 Linux 两步一键套件**：
   - **`OpenFOAM` (`ecosystem/openfoam_cfd/`)**：彻底删除 Windows-WSL TCP daemon，重构 `libamgxFoamSolver.so` 在同一 `icoFoam` Linux 进程（同 `PID`）内直连 `libamgxsh.so`，26.2 万网格 3D 方腔流 40 次压力求解速度场 `U` 误差 `4.77e-9`；
   - **`PETSc` (`ecosystem/petsc/`)**：定位并修补上游 `PETSc v3.21.6` 中 `config/BuildSystem/config/packages/amgx.py` 对 `self.cuda` (`nvcc`) 的硬依赖及 `amgx.cxx` 单进程上传路径，在无任何 CUDA 组件的纯 ROCm Linux 上原生打通 `--with-amgx-dir` 与命令行 `-pc_type amgx`（稳态求解较 CPU `-pc_type gamg` 快 `1.14×`，误差 `1.06e-10`）；
   - **`pyamgx` (`ecosystem/pyamgx/`)**：上游绑定零改动通过 ELF `rpath` 原位直连 `libamgxsh.so`，`18/18` 非 CuPy 单测全过，`80³` 热传导 AMG setup 较 Windows WDDM 提速 **`2.04×`**（`3.03s -> 1.49s`）、稳态 solve 提速 **`1.37×`**（`140.1ms -> 102.0ms`，较同机 CPU 快 `18.13×`）。

---

## 7. 第四战役：WSL2 Linux RDNA4 四大热路径深度调优——百万行 `FP64` 全线反超 `DGX Spark (GB10)` (`12:10 ～ 15:10`)

初版 WSL2 `libamgxsh.so` 在跑全套 16 组双机基准时暴露惊天异常：`32³ FGMRES_AGGREGATION` 的 Solve 从 Windows 下的 `52.3 ms` 劣化至 **`948 ～ 2,575 ms`**，`64³` 更是劣化至 **`22,155 ～ 23,575 ms`** 并在第 4 个算例触发 `CUSPARSE_STATUS_ALLOC_FAILED` OOM 崩溃！通过第四轮三路正交 `git worktree` + `LD_PRELOAD` API 拦截剖析，连拔 **4 颗底层性能钉子**，实现史诗级逆转：

1. **钉子 1（跨 VM 显存池抖动）：第三方库 `rocSPARSE` 默认异步池 `ReleaseThreshold = 0` 陷阱（`src/global_thread_handle.cu`）**：
   - `LD_PRELOAD` 拦截抓获：单次 `32³` 10 步求解竟触发 `224` 次 `hipDeviceSynchronize`（`632.6 ms`）与 `128` 次 `hipMallocAsync`（`102.7 ms`）。根因是原版 AMGX 将 `cudaMemPoolSetAttribute(mem_pool, cudaMemPoolAttrReleaseThreshold, UINT64_MAX)` 绑在了未开启的 `#ifdef USE_CUDAMALLOCASYNC` 下（AMGX 自身用 `DeviceMemoryPool`）；但在 ROCm 中，**`rocSPARSE` 内部自行调用了原生默认异步池**，默认 `threshold = 0` 导致每次流同步都将缓存显存退回宿主 Windows WDDM 内核并重做跨 VM 映射！独立开启保留阈值后，`128` 次 `hipMallocAsync` 骤降至 **`0.127 ms`（快 `810×`）**，`64³` Solve 立提 **`118.8× ～ 173.7×`**。
2. **钉子 2（稀疏算子重分析风暴）：`HIPSPARSE_SPMV_CSR_ALG2` 去自适应 `preprocess` + 线程/流隔离持久工作区 + `factor8` 分流阈值（`src/amgx_cusparse.cu`）**：
   - 初版在 `generic_SpMV` 热循环内每次调用 `ALG1` (`CSR_ADAPTIVE`) + `hipsparseSpMV_preprocess` 重扫整张 CSR 矩阵行长并反复申请工作区。切换至无需结构预分析的 `HIPSPARSE_SPMV_CSR_ALG2` (`CSR_STREAM`)、按 `(device, thread, stream, slot)` 持久复用工作区（非默认流配 event 防 ABA）、省略默认流冗余 `SetStream`，并将小矩阵走自研单 Kernel `csrmv<16>` 的阈值从 `128×SM×3 (12,288)` 提至 `128×SM×8 (32,768)`（`24³` 中间层单次 SpMV 从 `48.2 μs` 降至 `5.0 μs`，快 **`9.65×`**）。
3. **钉子 3（Krylov 正交化同步墙）：`CUBLAS_POINTER_MODE_DEVICE` 链式顺序 Modified Gram-Schmidt（`src/amgx_cublas.cu`、`fgmres_solver.cu`、`gmres_solver.cu`）**：
   - 原版 MGS 内循环在 Host Pointer Mode 下每做一次内积 `dotc` 就跨 WSL2 阻塞等 8 字节标量回传 CPU 取负再发 `axpy`。引入专用设备指针句柄 `DevicePointerBlas`，严格保持顺序 MGS 浮点代数次序不变（`dotc -> negate_mgs_scalar<<<1,1>>> -> axpy` 全在 GPU 流内链式排队，每列末尾仅做 1 次 `cudaMemcpy` 回传整列 Hessenberg 系数），使 `32³` 复数 `HELMHOLTZ_COMPLEX_GMRES` Solve 从 `1,039.0 ms` 暴跌至 **`157.5 ～ 166.7 ms`（提速 `6.6×`，反超 `DGX Spark` `304.1 ms` 达 `1.82×`）**！
4. **钉子 4（自研向量与 Jacobi 平滑器隐式同步）：消除 `rocThrust` 逐层阻塞同步与裸 `inner_product`（`src/blas.cu`、`block_jacobi_solver.cu`、`aggregation_amg_level.cu`、`sm_utils.inl`）**：
   - 将 `axpby` / `axpbypcz` 及 `BlockJacobi` 1x1 前后平滑从每次附带流同步的 `thrust::for_each / transform` 替换为零分配原生 grid-stride Kernel（微基准快 `2.01× ～ 10.39×`，96 组边界逐位全等），将聚合层 `error_scaling` 裸 `thrust::inner_product` 替换为零分配 `dotc` 并移除多余 `cudaStreamSynchronize`。`100³` `PCG_AGGREGATION_JACOBI` Solve 从 `299.3 ms` 进一步压至 **`202.2 ms`（反超 `DGX Spark` `254.4 ms` 达 `1.26×`）**，`OpenFOAM` 40 次纯压力求解从 `9.18 s` 压至 **`3.11 s`（反超 CPU `4.84 s` 达 `1.56×`）**！

### 终极双机正面对决总表（WSL2 Linux `RX 9070 XT` vs 原生 Linux `DGX Spark GB10`）
- **百万行 `100³`（`1,000,000` 行、`6,940,000` 非零元，`FP64`）四大主流 V-cycle 配置与复数 `dZZI` 全部反超 `DGX Spark`**：
  - `HELMHOLTZ_COMPLEX_GMRES (32³ dZZI)`：**`166.68 ms`** vs Spark `304.13 ms`（**快 `1.82×`**，L2 差 `4.13e-16`）
  - `FGMRES_AGGREGATION (100³)`：**`337.27 ms`** vs Spark `571.58 ms`（**快 `1.69×`**，最高实测 `296.35 ms`，L2 差 `6.47e-16`）
  - `PBICGSTAB_CLASSICAL_JACOBI (100³)`：**`51.74 ms`** vs Spark `67.71 ms`（**快 `1.31×`**，Setup `173.32 ms` 持平 Spark `173.40 ms`，L2 差 `5.46e-16`）
  - `FGMRES_CLASSICAL_AGGRESSIVE_PMIS (100³)`：**`65.59 ms`** vs Spark `85.47 ms`（**快 `1.30×`**，较昨晚 Windows `753.35 ms` 提速 **`11.5×`**，L2 差 `5.34e-16`）
  - `PCG_AGGREGATION_JACOBI (100³)`：**`202.19 ms`** vs Spark `254.41 ms`（**快 `1.26×`**，较昨晚 Windows `399.24 ms` 提速 **`1.97×`**，L2 差 `5.26e-16`）
- **双端 `166` 项原厂自包含单测**：CUDA 13.0 与 WSL2 Linux ROCm 10.2 均为 **`143 PASSED / 23 既有排除项 / 0 差异`**。
