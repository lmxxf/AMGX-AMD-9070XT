# OpenFOAM icoFoam → Windows ROCm AMGX：真实三维 CFD 验证

已在 `amd9070` 完成两次 64³、20 时间步的三维顶盖驱动方腔流。
标准 `icoFoam` 未改动：动量方程保持 OpenFOAM 原生求解，仅压力方程通过
`libamgxFoamSolver.so` 调用常驻 Windows GPU 守护进程和已有 `amgxsh.dll`。

## 本次提交的最终复现结果

- OpenFOAM：Ubuntu 24.04 官方包 `1912.200626-2build3`，DP / Int32，串行。
- Windows GPU：守护进程实测 `AMD Radeon RX 9070 XT (gfx1201)`。
- WSL CPU：Intel Core Ultra 7 270K Plus；CPU 基线为单进程原生 GAMG。
- 单位立方体，262,144 个六面体单元，压力矩阵 1,810,432 个非零元。
- 顶盖沿 x 方向速度 1，其余五壁静止；`nu=0.01`，Re=100。
- `deltaT=0.005`，20 步到 `t=0.1`，每步两个 PISO 压力求解，共 40 次。
- 两条路径压力 `tolerance=1e-7, relTol=0`；速度 `tolerance=1e-8, relTol=0`。
- 这是短时瞬态积分的后端一致性验证，不是稳态方腔基准收敛研究。

| 全部内部单元的对账指标 | 实测值 |
|---|---:|
| U 相对 L2 误差 | 4.773224430128071e-9 |
| U 最大逐分量绝对误差 | 5.090717693001973e-9 |
| U 最大逐单元向量模误差 | 5.312961190113656e-9 |
| p 相对 L2 误差 | 5.941760103138848e-6 |
| p 最大绝对误差 | 7.618165261957799e-7 |
| CPU GAMG 完整 icoFoam 墙钟时间 | 8.522212352 s |
| GPU 桥接完整 icoFoam 墙钟时间 | 16.738821545 s |
| GPU 热态压力 solve 中位数，排除第一次 | 251.979 ms |
| GPU 热态压力 solve 均值 / P95 | 246.989744 / 274.8363 ms |
| GPU setup/resetup 中位数，20 次 | 65.43465 ms |

**此集成目前没有加速收益。** CPU/GPU 总时间均排除 blockMesh，包含
`icoFoam` 运行及最后一次场输出。GPU 分项时间使用同步后的 AMGX API 墙钟计时，
排除 TCP、CSR 转换和上传；包含运行时及内核启动开销，不是纯内核 HIP event 时间。
本次没有独占设备预约，复现后确认同机其他 `amgx_tests_launcher.exe` / Python
工作负载存在；这些时间只代表本次集成观测，不应据此声称独占硬件性能。
原始压力残差、迭代次数和逐次计时在 `results/`，详细摘要在
`openfoam_3d_cavity_results.json`。

未做压力 gauge 平移，也没有只比较采样点：`compare_fields.py` 解析双方完整
`0.1/U`、`0.1/p`，严格检查单元数与有限性，对所有单元计算误差。
完整 ASCII 场保留在远程 `/opt/amgx-openfoam-lab/cases/{cpu,gpu}/0.1/`；
摘要提交了解向量 float64 字节哈希、原始场文件哈希和采样值，避免将大场文件塞进 Git。

## 两个关键验证

1. **本例的 A 并非跨时间步恒定。** 插件逐次比较完整 CSR 模式和 float64 系数，
   观测到 1 次初始 setup、19 次系数替换/resetup、20 次仅 RHS/初值更新。
   同一时间步的第二次 PISO 修正复用层级。定网格、定步长并不保证动量方程
   对角倒数 rAU 及由其构造的压力矩阵不变。
2. **相同 tolerance 字面值不足以保证相同残差准则。** 插件调用本版本
   `lduMatrix::solver::normFactor` 获得 S，将 RHS 和初值除以 S，保持 A 不变；
   AMGX 使用绝对 L1 残差 `1e-7`，返回解再乘 S。这使 AMGX 的 L1 残差与
   OpenFOAM 的归一化 L1 残差在代数上对应。返回后再次用 OpenFOAM `Amul`
   计算真实残差，未通过则直接报错，无 CPU 兜底。

## 构建与复现

本机需要 Python 3、OpenSSH 和 `ssh amd9070`。所有新增文件均在本目录。

```bash
# 首次安装；apt 仅执行获授权的官方软件安装
python3 ecosystem/openfoam_cfd/scripts/reproduce.py --prepare

# 已准备好环境后，完整增量构建及 CPU/GPU 复跑
python3 ecosystem/openfoam_cfd/scripts/reproduce.py
```

Ubuntu 的二进制 `openfoam` 包实际没有 `wmake` 和开发头文件。
`prepare_wsl.sh` 安装官方运行包，再将同版本 Ubuntu 发行版源码取到
`/opt/amgx-openfoam-lab/openfoam-1912.200626`，仅用其中 wmake/头文件编译插件，
插件链接发行版 `/usr/lib/libOpenFOAM.so`。没有重编 OpenFOAM，没有改业务源码，
也没有修改系统 apt sources；额外 deb-src 配置在专属 lab 内。

脚本执行游戏/大进程检查、同步、Windows 编译、wmake、网络探测、两条完整
icoFoam 路径、全场对账、守护进程关闭及 DLL 哈希复核。
超过 1 GB 的进程除 Memory Compression / vmmemWSL 外均拒绝自动运行，先人工检查。
不杀死其他工作负载。两次实跑前均检查未发现大型游戏。

Windows 工作目录仅为 `D:\AMGX-Lab\openfoam-lab`；以下为只读依赖：

- `D:\AMGX-Lab\hip-build\amgxsh.dll` / `amgxsh.lib`
- `D:\AMGX-Lab\source\include\amgx_c.h` 及其 `amgx_config.h`
- 已有 ROCm SDK、MSVC 工具链

`results/lifecycle.json` 记录运行前后 DLL SHA-256 完全一致，并验证退出后
`amgx_gpu_daemon.exe` 进程数为 **0**。

## TCP 协议与实现边界

实测 WSL `127.0.0.1` 连接拒绝；宿主机 NAT 网关 `172.29.192.1` 可用，
100 次小消息往返中位数 62.698 微秒，最小 51.24 微秒。
脚本动态检测网关，守护进程只绑定该接口的 19070 端口，不监听所有网卡。

原生 little-endian：6 个 uint32 header 为 magic `0x414d4758`、版本 1、
命令、n、nnz、系数变化标志。INIT=1 发送 int32 row[n+1]/col[nnz]、
float64 values[nnz]/rhs[n]/x0[n]；UPDATE=2 仅在系数变化时发送 values，
始终发送 rhs/x0。返回 int32 status/iterations/action，4 个 float64
upload/setup/solve 毫秒与残差，然后 float64 x[n]。STOP=3、PING=4 仅返回 int32 0。
套接字支持分片收发、TCP_NODELAY，并在异常时中止；命令不涉及其他目录或程序。

守护进程只初始化一次 AMGX 资源和句柄，客户端连接及 CSR 缓存也跨 OpenFOAM
短生命周期的 solver 对象保留。LDU 上三角值填入 lowerAddr 行的 upperAddr 列，
下三角反向填入；每行按列排序。插件忠实使用进入 solver 时的对角与 source，
不重复施加 pRef，也不重写边界修正。

插件明确限制串行 DP/Int32、无耦合边界的压力矩阵。本算例满足这些条件。
分布式分区、周期/processor 耦合面、多矩阵并发及传输优化不在本实现内。
