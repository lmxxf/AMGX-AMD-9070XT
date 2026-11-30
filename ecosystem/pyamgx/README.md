# Linux 原生 pyamgx：一键安装与 80³ 热传导验证

Python 进程直接调用官方 Cython 绑定 → `libamgxsh.so` → ROCm GPU。
不使用 submodule、Windows DLL、守护进程或跨系统通信，不修改上游绑定源码。

## 克隆后使用

先将本仓库的 Linux HIP 后端安装到 `build-hip/install`，然后在仓库根目录运行：

```bash
bash ecosystem/pyamgx/install_linux.sh
bash ecosystem/pyamgx/run_demo_linux.sh
```

使用其他只读 AMGX 安装目录时：

```bash
AMGX_DIR=/path/to/amgx/install bash ecosystem/pyamgx/install_linux.sh
bash ecosystem/pyamgx/run_demo_linux.sh
```

需要系统已有 Python 3 开发环境及 venv、C 编译器、Git、binutils。
脚本不会运行 sudo、安装系统软件、重编或改动 AMGX。

安装入口在本目录建立 `.venv`，仅安装 Cython、NumPy、SciPy、pytest、setuptools、wheel
及其轻量依赖；浅拉取 [官方 pyamgx](https://github.com/shwina/pyamgx)
固定提交 `6229ff008ee5a264cfc1799eeb2f83d96da0aadc` 到 `.upstream/pyamgx`。
通过 `AMGX_DIR`、`AMGX_BUILD_DIR` 和 `-Wl,-rpath` 构建安装，`setup.py`、`.pyx`、`.pxi`
和官方测试源码均不修改。安装后核对 Git 提交、源码差异、ELF rpath 与 `/proc/self/maps`。

运行入口先执行全部 18 项非 CuPy 官方测试，再跑默认 512,000 自由度热传导对账，
任一阶段失败即返回非零。两个整体依赖 CuPy 的测试文件明确不收集，不安装 CuPy，
不改断言、不替换 GPU API。固定 pytest 7.4.4 保留上游 nose 风格 setup/teardown。

## amd9070 WSL2 实测

环境为 Ubuntu 24.04、RX 9070 XT、Linux 原生 ROCm 10.2。
只读使用 `/home/lmxxf/work/AMGX-AMD-9070XT/build-hip/install`。
从空目录创建 venv，实际执行了上述两个入口；GPU 运行前指定 `tasklist` 检查未发现游戏。
验证时清除了 `LD_LIBRARY_PATH` 和 `PYTHONPATH`，依靠扩展与 AMGX 的 ELF rpath 加载。

- 官方非 CuPy 测试：**18 passed，0 failures / errors / skipped**。
- Python 进程只加载指定安装目录的 `libamgxsh.so`；运行前后库 SHA-256 一致。
- `gpu_sync()` 自动识别已加载 HIP/CUDA 运行时；本次同步实际调用
  `/opt/rocm/core-10.2/lib/libamdhip64.so.7.17.26434-0000000` 的 `hipDeviceSynchronize`。
  支持 `/opt/rocm/core-10.2/lib/libamdhip64.so` 和 loader 可见的 `libamdhip64.so`。
- 未下载几 GB 的工具链、CuPy 或其他 GPU 框架；磁盘实测见 `results/disk_usage.log`。

| 指标 | 本次 Linux 原生 ROCm | 昨晚 Windows WDDM | Windows / Linux |
|---|---:|---:|---:|
| AMG setup | 1.489992 s | 3.034458 s | **2.04×** |
| 热态 solve 中位数 | 101.992 ms | 140.079 ms | **1.37×** |
| 同机 SciPy CG + Jacobi，单线程 | 1.849418 s | 3.126889 s | 1.69× |
| GPU solve / 同机 CPU 的加速比 | **18.13×** | 22.32× | — |

Linux setup 耗时降低 **50.90%**，稳态 solve 耗时降低 **27.19%**。
Linux 三次 solve 原始时间为 95.776、101.992、102.444 ms，均为 8 次迭代。
上传 17.630 ms，首次预热求解 180.530 ms；上传 + setup + 首次求解共 1.688152 s，
不含 Python/AMGX 初始化与 CPU 装配时间。稳态加速比仅比较 solve，不包含 setup。

这是同机历史记录与本次测量的对比，不是受控交替 A/B；库构建、时钟和后台负载可能不同，
不能把差异全部归因于 WDDM。CPU 基线固定一线程，也不代表 CPU 全核最佳性能。

## 方程与精度

求解单位立方体上 `-div(K grad(T)) = q`，80³ 内点、齐次 Dirichlet 边界。
`K = material(x,y,z) diag(100,1,0.1)`，含分层跳变和低导热球形夹杂；
面系数使用调和平均，CSR 对称正定，3,545,600 个非零元，原始 CSR 约 44.6 MB。
构造阶段预计低于 1 GB，FGMRES(30) 基向量约 254 MB，AMG 工作空间预计低于 2 GB。

GPU 使用 FP64 `dDDI`、FGMRES(30) + classical AMG，与保留的 Windows 配置逐项核对相同；
CPU 使用 SciPy CG + Jacobi。相对容差均为 `1e-8`，每次 GPU solve 清零初猜并同步。

- Linux GPU 真实相对残差：`9.312232484790933e-9`。
- Linux CPU 真实相对残差：`9.828016698029018e-9`，510 次迭代。
- GPU 解相对 CPU 解的 L2 误差：`8.848936547612496e-10`。
- Linux/Windows 矩阵与 RHS 的完整 SHA-256 相同：
  `818b61283b84008ac7b8b89c2ba2544363492ea3d840183218605f06cdc3bc07`。

残差由 SciPy 对完整向量重新计算，不只引用 AMGX 内部状态。
`results/*.cpu.npy`、`*.gpu.npy` 在运行时生成并忽略提交，便于独立复算。

## 目录

- `install_linux.sh` / `run_demo_linux.sh`：日常两个入口。
- `demo_3d_anisotropic_heat.py`：方程装配、CPU/GPU 求解和完整残差验证。
- `linux_metadata.py` / `summarize_linux.py`：源码/动态库审计、JUnit 校验和历史对比。
- `requirements_linux.txt`：固定本次验证的依赖版本。
- `linux_rocm_pyamgx_results.json`：本次完整结果与 Windows 对比。
- `results/`：当前 Linux 原始日志、测试 XML、动态链接和安装元数据。
- `legacy/`：少量核心 Windows/CUDA 历史记录；重复元数据、旧复现脚本和中间日志已清理。

`.venv/`、`.upstream/`、解向量均不提交；没有 Git submodule。
