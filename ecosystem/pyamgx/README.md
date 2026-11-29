# pyamgx 原位挂载与 512k 热传导验证

**状态：原位构建通过、512k 三维各向异性热传导 PDE 对账通过；合入主仓 `global_thread_handle.cu` 零字节分配守卫（`ddf7d7a`）更新 `amgxsh.dll` 后，Windows 下全部 18 项非 CuPy 官方单元测试已实现 `18 / 18 (100%) PASSED`（`failures="0"`，见 `windows_official_tests_after_guard_fix.xml`；其余 2 个文件因 Windows ROCm 尚无官方预编译 CuPy wheel 未收集）。**
原始未打零字节守卫前的快照保留在 `pyamgx_validation_results.json` 中以供历史溯源。
没有用跳过、伪造 CuPy 或替换 AMGX C API 的方式掩盖问题。

## 来源、边界与构建

- 官方仓库：https://github.com/shwina/pyamgx
- 固定提交：`6229ff008ee5a264cfc1799eeb2f83d96da0aadc`。
- 分支：`drone-ecosystem-pyamgx`；所有提交文件均位于 `ecosystem/pyamgx/`。
- Windows 专属环境：`D:/AMGX-Lab/pyamgx-lab/.venv`，由现有 Python 创建；未向 Strata 的共享 venv 安装包。
- AMGX 只读引用：`D:/AMGX-Lab/hip-build/amgxsh.dll`、`amgxsh.lib`、`D:/AMGX-Lab/source/include`。
  没有修改或重编 AMGX。产物哈希与时间戳见 `remote_amgx_sha256.json`、`windows_source_audit.json`。
- 原位扩展：`D:/AMGX-Lab/pyamgx-lab/pyamgx-src/pyamgx.cp312-win_amd64.pyd`，通过独立 venv 的 `.pth` 挂载。
- 唯一上游构建修改：`setup.py` 中 `-fopenmp` → `/openmp`，去掉 `-lgomp`，见 `windows_setup.patch`。
- `.pyx/.pxi` 和官方测试源码保持原样；远程逐文件 SHA256 与固定 Git 提交对账，见 `windows_source_audit.json`。
- MSVC 环境由指定 `vcvars64.bat` 初始化；`os.add_dll_directory` 的句柄在 `runtime_env.py` 中保活。
- `logs/windows_build_forced.log`、`logs/cuda_build_forced.log` 保存真实强制编译和链接输出。
- Python 依赖版本分别锁定在 `requirements_windows.lock`、`requirements_cuda.lock`。

## 官方测试的真实状态

| 执行方式 | 通过 | 失败 | 收集错误 | 说明 |
|---|---:|---:|---:|---|
| Windows 原样全套 | 0 | 0 | 2 | CuPy 缺失，收集阶段中断 |
| Windows 平台兼容（零字节守卫修复前） | 9 | 9 | 2 | 3×3 默认小矩阵触发 `global_thread_handle.cu:125` 零字节分配报错 |
| **Windows 平台兼容（`ddf7d7a` 零字节守卫修复后）** | **18** | **0** | 2 | **全部 18 项非 CuPy 官方单测 100% 全绿通过（`1.19s`），仅 2 个依赖 Linux CuPy 的文件无法收集** |
| Spark CUDA 原样 | 37 | 3 | 0 | CuPy 14 移除了旧 `cupy.sparse` 名称；失败后清理另有原生异常 |
| Spark CUDA 真实 CuPy 名称兼容 | 40 | 0 | 0 | 使用真正的 `cupyx.scipy.sparse`，非替身 |

平台兼容措施均在外部测试入口显式启用，未修改测试断言或绑定：

- 固定 `pytest==7.4.4`，保留上游 nose 风格 `setup/teardown`。
- Windows `--windows-tempfiles` 使用 Python 3.12 的 `NamedTemporaryFile(delete_on_close=False)`，
  允许原生 C++ 在临时文件保持打开时读取，仍正常删除临时文件。
- CUDA `--cupy-legacy-sparse` 显式令 `cupy.sparse = cupyx.scipy.sparse`；GPU 数组与稀疏矩阵都是真实 CuPy 对象。

Windows 剩余阻塞：

1. 官方测试直接依赖 CuPy。目标 venv 没有原生 Windows ROCm CuPy，查询的 ROCm wheel 仅提供 Linux。
   参考 https://pypi.org/pypi/cupy-rocm-7-0/json 、https://pypi.amd.com/simple/amd-cupy/ 。
   `amd-cupy` 在公共 PyPI 上下载到的 1.4 KB 包不是可用的 ROCm CuPy 实现，没有拿它冒充依赖。
2. 独立运行 `test_solve_defaults` 复现现有 DLL 对 3×3 单位矩阵默认 setup 的错误：
   `Allocating memory buffer of size 0!!!`，位置 `src/global_thread_handle.cu:125`。
   后续部分错误是资源生命周期级联；不能将 9 个失败都解释成独立根因。
   详见 `logs/windows_default_solver_diagnostic.log`。
   修复需要变更并重编被本任务要求只读的 AMGX 库，本目录没有越界修改。

原始完整日志、JUnit XML 均保留。`reproduce_windows.py` 即使继续完成 PDE，也会因官方套件失败返回非零；
本次返回码见 `windows_run_exit_codes.json`，不以 PDE 成功冒充整体通过。

## 80³ 稳态热传导

求解 `-div(K grad(T)) = q`，单位立方体内部 `80×80×80` 网格、齐次 Dirichlet 边界。
`K = material(x,y,z) diag(100,1,0.1)`；材料具有 1→10 的分层跳变和 0.1 的球形夹杂。
热源为非均匀高斯热源加常数项。面导热系数取调和平均，离散矩阵对称正定。

- 自由度：512,000；非零元：3,545,600；CSR 原始存储：44,595,204 字节。
- 精度：FP64，`dDDI`；相对容差 `1e-8`；CPU 为 Jacobi 预条件 CG。
- 两机读取同一份序列化矩阵/RHS，完整数据 SHA256：
  `818b61283b84008ac7b8b89c2ba2544363492ea3d840183218605f06cdc3bc07`。
- 每次计时前清零初猜、同步 GPU；预热一次，随后三次稳态求解取中位数。
- CPU 的 BLAS/OpenMP 固定为 1 线程；这不是全核 CPU 最优性能基线。
- 所有残差由 SciPy 重新计算 `norm(A@x-b)/norm(b)`，不只引用求解器内部残差。

| 机器 / 方法 | 迭代数 | 求解秒数 | 真实相对残差 | 相对同机 CPU 稳态加速 |
|---|---:|---:|---:|---:|
| Windows SciPy CG + Jacobi | 510 | 3.126889 | 9.828e-09 | 1× |
| RX 9070 XT，FGMRES + classical AMG | 8 | 0.140079 | 9.312e-09 | 22.32× |
| Spark SciPy CG + Jacobi | 510 | 1.562289 | 9.828e-09 | 1× |
| Spark GB10，FGMRES + aggregation AMG | 26 | 1.631044 | 4.286e-09 | 0.96× |

- AMD GPU 解相对本机 CPU 解的 L2 误差：`8.849e-10`。
- HIP 与 CUDA GPU 解的相对 L2 差：`8.630e-10`。
- 两机 CPU 解的相对 L2 差：`1.161e-15`。
- AMD 上传 `0.0173 s`，AMG setup `3.0345 s`，
  首次预热 `0.2467 s`；合计 `3.2985 s`。
  因而本轮单次端到端求解没有快于 `3.1269 s` 的 CPU；稳态加速适用于摊销 setup 的重复求解。
- 不同测量轮存在时钟和后台负载波动；表格采用最后一次完整复现，不挑最快的一轮。

CUDA classical AMG 在现有库中报 `cudaErrorInvalidDeviceFunction`，见 `logs/cuda_heat80.log`。
因此 CUDA 对照明确使用 aggregation AMG。两个 GPU 的算法配置不同，不能把时间比直接归因为硬件差异。
完整配置、三次原始计时、setup/预热时间见对应 JSON。

每批远程 GPU 工作前均检查指定 `tasklist`；快照只见系统内存压缩和 vmmemWSL，没有识别到大型游戏。
这是共享工作站测量，非独占基准测试。

## 复现

从当前目录执行；所有本地产物保留在本目录、所有远程写入保留在专属 lab：

```sh
# 建立本地隔离环境与只读 CUDA 库挂载，运行 40 项 CUDA 对照测试及 PDE。
bash build_cuda.sh > logs/cuda_reproduction.log 2>&1

# 克隆固定上游 → 同步 → 创建 Windows 独立 venv → MSVC 原位构建
# → GPU 任务检查 → 原样/兼容测试 → 共享输入 PDE → 取回日志和结果。
# 已知官方测试失败时，最终退出码非零是预期且必要的行为。
.venv/bin/python reproduce_windows.py > logs/windows_reproduction.log 2>&1

# 逐文件核对源代码，并独立复算各解的真实残差和跨后端误差。
.venv/bin/python analyze_results.py > logs/analysis.log
```

单独在 Windows lab 编译可运行 `build_windows.cmd --force`；仅重编 Python 扩展，不重编 AMGX。
`upstream/`、venv、矩阵压缩包、解向量不提交；可由上述入口生成。
提交内容包含程序、版本/源码审计、测试 XML、原始日志和汇总 JSON。
