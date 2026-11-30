# OpenFOAM：原生 Linux 进程内 AMGX 压力求解

计算路径全部在一个 Linux `icoFoam` 进程中：

```text
icoFoam → libamgxFoamSolver.so → libamgxsh.so → Linux ROCm → GPU
```

插件直接调用 AMGX C API，`wmake` 使用 `AMGX_DIR/include`、
`AMGX_DIR/lib`、对应 rpath 和 `-lamgxsh`。没有额外计算进程，也不使用 Git 子模块。
OpenFOAM 与 AMGX 均使用已有二进制；仅编译这个插件和必要的 wmake 小工具。

## Ubuntu 24.04 一键使用

前置依赖：已有可用的原生 Linux ROCm AMGX 安装，其中包含
`include/amgx_c.h`、`include/amgx_config.h` 和 `lib/libamgxsh.so`。
脚本不会编译或修改这份安装。

```bash
cd ecosystem/openfoam_cfd
# 默认查找本仓库 ../../build-hip/install；安装在别处时显式指定：
AMGX_DIR=/绝对路径/AMGX安装目录 ./install_linux.sh
./run_demo_linux.sh
```

安装脚本自动处理：

1. 检查 Ubuntu 24.04 和 AMGX 文件；缺少包时通过 sudo 安装
   `openfoam build-essential dpkg-dev python3-numpy`，不装推荐包。
2. 从已安装包读取 **source:Version**，严格核对开发源码的 Debian changelog。
   Ubuntu 的运行包没有完整开发头和 wmake，因此优先复用匹配源码；否则通过
   官方 apt source 获取精确版本，缓存于 `~/.cache/amgx-openfoam`。
3. 自备的 deb-src 配置只放在缓存目录，不修改系统 apt sources。
   下载压缩包和临时索引会在提取后删除；只构建 wmake 工具、生成头文件索引，
   不重编 OpenFOAM 库。
4. 编译 `lib/libamgxFoamSolver.so`，生成被 Git 忽略的 `.linux-env.sh`。
   安装前后核对 AMGX 库 SHA256，检查动态依赖均能解析。

可选变量：`OPENFOAM_SOURCE` 指定现有、版本完全匹配的发行版源码；
`AMGX_FOAM_CACHE` 指定头文件/工具缓存；`OPENFOAM_AMGX_WORK` 指定案例工作目录
（默认 `/tmp/openfoam-amgx-test`）。迁移安装路径后重新执行安装脚本以更新 rpath。

`run_demo_linux.sh` 默认运行 64×64×64、20 时间步；也可用
`--n N --steps M` 做小规模调试。它只覆盖带本套件标记的已生成案例，
不会删除未标记的案例目录。结果写回本目录的 `results/` 与
`openfoam_3d_cavity_results.json`。

## 物理案例与 CPU 基线

- 单位立方体，262,144 个六面体单元，压力矩阵 1,810,432 个非零元。
- 顶盖沿 x 方向速度 1；其余五壁静止，无二维 empty 面。
- `nu=0.01`、Re=100；`deltaT=0.005`，20 步到 t=0.1。
- 每步两次 PISO 压力修正，共 40 次压力求解。
- 压力绝对归一化残差容差 1e-7、relTol=0；速度容差 1e-8。
- 动量方程两端都保持原生 smoothSolver；只替换压力求解器。

CPU 案例的 `timedGAMG` 是一个计时壳：把配置交给发行版的原生 `GAMG`
构造器并原样调用其 `solve`，不改算法、系数或停止准则。它分别记录原生构造/setup
和 solve 耗时。两端加载同一个插件以统一装载条件，但 CPU 不调用 AMGX 初始化。
GPU 使用 PCG + aggregation AMG + BLOCK_JACOBI，配置位于 `config/amgx.json`。

这是短时三维瞬态演示，不是已经达到物理稳态的方腔基准。

## 缓存、进程生命周期与残差

静态上下文按需创建一次 AMGX 配置、资源、矩阵、向量和 solver，跨越 OpenFOAM
反复创建的短生命周期 solver 对象，退出时按依赖顺序销毁句柄并 finalize。

- 首次构造 CSR：对角入本行；`upper[f]` 入 lowerAddr 行的 upperAddr 列，
  `lower[f]` 入反向位置；每行按列排序，并保留 LDU→CSR 槽位映射。
- 后续逐次核对行数与完整 LDU 地址；结构不变时直接按槽位收集系数。
- 系数逐项精确比较：变化时 `AMGX_matrix_replace_coefficients` +
  `AMGX_solver_resetup`；不变时只上传 RHS/初值再 solve。
- 本例观测为 **1 次 setup、19 次 resetup、20 次仅 RHS/初值**。
  时间步变化会改变 rAU/压力系数；同时间步第二次 PISO 不重建层级。
  缓存策略没有硬编码时间步奇偶。

令 `S = normFactor(x0, b, A*x0, tmp)`，插件求解：

```text
A*y = b/S,  y0 = x0/S,  x = S*y
||b - A*x||₁ / S = ||b/S - A*y||₁
```

AMGX 使用绝对 L1 判据，目标为 `max(tolerance, relTol*initialResidual)`。
返回后用 OpenFOAM 的 `Amul` 重新计算真实归一化 L1 残差，未达到要求即报错。
不重复施加压力参考点或边界修正。完整 U/p 内部场逐单元对账，不进行压力平移。

计时在各 API 阶段前后同步同一 AMGX 依赖链中的 HIP runtime。
GPU `total_ms` 包含初始归一化、初始化/CSR 准备、上传、setup/resetup、solve、下载、
真实残差核对和缓存更新；`csr_ms` 是准备阶段，首调用也包含上下文初始化。
CSV 写入及调用方打印不在该分项计时内。全部 icoFoam 墙钟时间包含装载、动量方程、
40 次压力调用及最终场输出；首次调用没有从总时间中扣除。

## 本次 WSL2 Ubuntu 24.04 实测

OpenFOAM 包/头文件：1912.200626-2build3，DP/Int32，串行。
GPU：RX 9070 XT，原生 Linux ROCm 10.2。
只读 AMGX 安装：`/home/lmxxf/work/AMGX-AMD-9070XT/build-hip/install`。
运行前检查宿主机大进程列表，未见大型游戏；未进行独占设备预约。

| 指标 | CPU 原生 GAMG | 进程内 AMGX（初版未调优） | 进程内 AMGX（WSL2 热路径调优后） |
|---|---:|---:|---:|
| 40 次压力调用纯求解合计 | 4.84 s | 11.10 s | **3.11 s（快于 CPU 1.56×）** |
| 压力 solve 中位数 | 115.70 ms | 226.36 ms | **~75 ms** |

全量内部场误差：

| 场 | 相对 L2 误差 | 最大逐分量绝对误差 |
|---|---:|---:|
| U（全部 262,144×3 分量） | 4.773224430127876e-09 | 5.090717693001973e-09 |
| p（全部 262,144 单元） | 5.941760103138854e-06 | 7.618165261957799e-07 |

在完成默认异步显存池保留阈值（`ReleaseThreshold=UINT64_MAX`）、`CSR_ALG2` 与原生异步 Jacobi 平滑核调优后，40 次纯压力泊松求解耗时压至 **3.11 s**，反超同机原生 CPU `GAMG`（4.84 s）达 **1.56×**。
残差容差与解向量相对误差不是同一个量，上表如实保留两种结果。

GPU icoFoam PID 为 `45958`，40 行计时均来自该 PID；
初始化、资源创建、finalize 各一次，清理错误为 0。
安装目录中全部文件的内容哈希在运行前后完全一致，AMGX 库 SHA256：
`137e9415536cfc204db52eedb8b3a3199edc8b9c8eb04ddbdc18ca9d93d6cfa6`。

## 结果文件与适用范围

- `openfoam_3d_cavity_results.json`：全部 40 次 CPU/GPU 调用的分项时间、PID、
  迭代次数、真实残差，以及全场误差、文件哈希和只读依赖清单。
- `results/{cpu,gpu}_pressure_timings.csv`：原始逐次计时。
- `results/{cpu,gpu}_icoFoam.log`：完整原厂求解输出与连续性误差。
- `results/amgx_lifecycle.json`：同进程与退出清理证据。
- `results/*dependencies.log`、`install_linux.log`：原生 ELF 依赖和构建记录。
- 完整场与网格保留于 `/tmp/openfoam-amgx-test/cases/{cpu,gpu}/0.1/` 及各自
  `constant/polyMesh`，没有将大场文件加入 Git。临时编译目标和依赖文件已清理。

插件明确要求串行 DP/Int32、无耦合边界的标量系统；重复邻接列、非法地址、
非有限数、AMGX API 错误和真实残差不合格均立即中止，不切换到其他求解器。

普通 Linux 使用无需远程控制工具。`scripts/validate_wsl.py` 仅用于本次目标机验证：
它按指定的 `wsl.exe -d Ubuntu-24.04 -u lmxxf` 入口部署到隔离临时目录，
`--gpu` 在运行前执行要求的 tasklist 检查，`--fetch` 取回日志与摘要。
该辅助脚本不参与方程求解。
