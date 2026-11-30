# PETSc 原生 PCAMGX / ROCm Linux 接入

**已在 amd9070 的 WSL2 Ubuntu-24.04、RX 9070 XT、ROCm 10.2 上验证通过。**
没有 nvcc，也没有链接 CUDA。PETSc 命令行原生的 `-pc_type amgx` 可用，未注册替代 PC 或绕开 PETSc KSP。

## 两步使用

需要 Ubuntu/Debian、可用的 ROCm GPU 运行环境，以及已经安装的 ROCm AMGX。
本脚本只读引用 AMGX，不下载或重编 AMGX；缺少基础开发包时会请求 sudo 安装最小依赖。

```sh
# 克隆本仓库后，在仓库根目录执行；无需 git submodule。
export AMGX_DIR="$HOME/work/AMGX-AMD-9070XT/build-hip/install"
export ROCM_PATH=/opt/rocm/core-10.2   # 普通 ROCm 安装可设 /opt/rocm
bash ecosystem/petsc/install_linux.sh
bash ecosystem/petsc/run_demo_linux.sh
```

第二个脚本会编译标准 C/MPI 演示，并实际执行：

```sh
./demo_petsc_amgx -n 64 -ksp_type fgmres -pc_type gamg -ksp_rtol 1e-8
./demo_petsc_amgx -n 64 -ksp_type fgmres -pc_type amgx -ksp_rtol 1e-8
```

脚本另外传入输出文件、参考解和不计时的视图选项，生成本目录的 `petsc_amgx_results.json`。
它在 WSL 下自动调用 Windows `tasklist`；发现未识别的大内存进程会停止，要求先检查。
本次也在每批 GPU 工作前执行了指定的 SSH tasklist 检查，未见大型游戏。

## 版本与补丁

固定 PETSc `v3.21.6` / `7f9a73a39755cd41bcb45634b94adb47ebe00f3b`，从官方 GitLab 浅克隆。
补丁只改 PETSc 两个文件，不改本仓库任何 AMGX 源码：

1. `config/BuildSystem/config/packages/amgx.py`：保留真实 MPI 依赖，移除 CUDA 依赖，
   检测共享 `libamgxsh.so` 和 HIP runtime；从 `ROCM_PATH` 添加头文件与库路径。
   因此仍然使用标准的 `--with-amgx-dir`，不要求 `--with-amgx-lib` 覆盖，也不会查找 nvcc。
2. `src/ksp/pc/impls/amgx/amgx.cxx`：HIP 查询当前设备，CUDA 数组分支仅在 PETSc CUDA 后端启用时编译；
   保留原来的 host AIJ/Vec 路径、PC 注册和 AMGX C API。单 MPI rank 使用标准
   `AMGX_matrix_upload_all` 和无 MPI communicator 的 AMGX 资源，避开非 MPI AMGX 不支持的分布式上传接口。

本环境的 AMGX 是 `CMAKE_NO_MPI=ON`。PETSc 自身使用 OpenMPI，**演示限定一个 MPI rank/一个 GPU**。
多 rank 上游路径仍保留，但需要支持 MPI 的 AMGX，本次没有验证它。

这是 **CPU PETSc AIJ/Vec + 真正运行于 GPU 的 AMGX 预条件器**，不是整套 PETSc HIP 矩阵/向量后端。
配置明确使用 `--with-cuda=0 --with-hip=0`；外层 FGMRES 在 CPU，PCAMGX 包含主机与 GPU 间数据传输。
`petsc_install_verification.json` 核实 `PETSC_HAVE_AMGX=1`、`PETSC_HAVE_AMGX_HIP=1`、无 CUDA、
动态依赖确实包含 AMGX 和 `libamdhip64`。

PETSc 为 release、实数 FP64、32 位索引、共享单库，关闭 Fortran、X、额外文档工具和 OpenMP。
依赖是编译器/make/git/python3/pkg-config、OpenMPI 开发包和 OpenBLAS 开发包；不构建外部大型软件栈。

## 64³ PDE 结果

单位立方体内 `64×64×64` 个内点、齐次 Dirichlet 边界的三维泊松问题，使用确定性的非均匀正源项。
7 点离散为对称正定 AIJ 矩阵：**262,144 自由度、1,810,432 非零元**，原始 CSR 约 23 MB。
Krylov 向量和 AMG 工作区预计低于 1 GiB；这是预先估算，不是显存峰值测量。

每种预条件器 setup 后预热一次，随后 3 次从零初猜开始的稳态求解取中位数。
诊断 `KSPView` 放在计时之外，避免 GPU 路径额外打印影响计时。
CPU 和外层 KSP 都为一个 MPI rank，OpenBLAS/OpenMP 环境设为 1 线程。

| 方法 | 迭代数 | 稳态中位秒数 | 真实相对残差 |
|---|---:|---:|---:|
| PETSc FGMRES + GAMG | 11 | 0.140122 | 4.187e-09 |
| PETSc FGMRES + ROCm AMGX | 14 | 0.122835 | 3.500e-09 |

- GPU 路径相对本次单线程 CPU GAMG 基线：**1.141×**。
- 两解相对 L2 差：**1.056e-10**。
- CPU setup `0.386494 s`；GPU setup `0.379441 s`。
- 含 setup 与首次预热求解：CPU `0.547007 s`，
  GPU `0.587646 s`，本例单次端到端没有加速。
- 残差均由 `MatMult`、`VecAXPY`、`VecNorm` 独立重算 `||Ax-b||₂/||b||₂`，不是只引用 KSP 内部估计。
- CPU 解用 PETSc binary viewer 保存，GPU 运行通过 `VecLoad` 读取并在 C 程序中计算相对误差。
- 两种 AMG 算法不同，且该桥接每次 PCApply 有数据传输；不要把时间比当作纯硬件性能比。

## 磁盘与产物

默认 scratch `/tmp/petsc-amgx-prefix`：

- 固定源码：`src/petsc-v3.21.6`，浅克隆/保留源码约 145 MB。
- 安装：`install/lib/libpetsc.so`，安装前缀共约 87 MB。
- 演示可执行文件和解向量：`demo/`。
- 安装成功即删除 `arch-rocm-amgx`，本次删除 81 MB，验证剩余中间 `.o` 为 0。
- 配置和构建失败时保留现场供排错，不伪装成功；再次成功后同样清理。

可用 `PETSC_AMGX_WORK_ROOT`、`PETSC_PREFIX`、`JOBS` 自定义位置和并发。
`N=32 bash run_demo_linux.sh` 可运行较小网格。`.local-petsc/`、源码 clone、tar、二进制解向量均忽略，不提交进 Git。
脚本只删除它的固定 scratch 架构目录，不清理或重编现有 AMGX 安装。
本次 AMGX 构建前后 SHA256：`137e9415536cfc204db52eedb8b3a3199edc8b9c8eb04ddbdc18ca9d93d6cfa6`。

关键证据：`logs/configure.log`、`logs/build.log`、`logs/install.log`、`logs/cpu_demo.log`、
`logs/gpu_demo.log`、`logs/final_disk_usage.log`，以及三个结果/安装/链接验证 JSON。
原始失败尝试日志也保留，便于核对适配过程。

`sync_remote.py` 是本次从工作站同步到 amd9070 WSL scratch 的辅助入口；普通 Linux 用户不需要它。
`verify_linux.py` 可在安装后只读检查链接与清理状态。该目录所有改动均为新增文件，没有 git submodule。
