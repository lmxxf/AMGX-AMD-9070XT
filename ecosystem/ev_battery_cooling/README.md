# Demo 4：新能源汽车电池包蛇形液冷板

```bash
bash ecosystem/ev_battery_cooling/install_linux.sh
bash ecosystem/ev_battery_cooling/run_demo_linux.sh
# 小网格仅用于调试，不代表百万网格成绩：
bash ecosystem/ev_battery_cooling/run_demo_linux.sh --fast
```

复用 `ecosystem/pyamgx/.venv`；缺少绑定时调用其安装入口，matplotlib 仅安装在虚拟环境。中文字体优先使用 Noto/WenQuanYi/黑体/微软雅黑，缺少时下载 Noto 到虚拟环境。不会编译或修改 `build-hip/install/lib/libamgxsh.so`，运行前后校验库 SHA256。运行入口通过 `/tmp/amgx_ecosystem_gpu.lock` 排他使用 GPU。

默认网格 **240 × 150 × 30 = 1,080,000** 个三维控制体；热矩阵 **7,464,600** 个非零元，FP64 `dDDI`。板尺寸 420 × 260 × 16 mm，铝导热率 167 W/(m·K)、体积热容 2.43e6 J/(m³·K)。24 块顶面热流斑模拟电芯接触面，23 块各 65 W，第 10 块（零基 row=1、col=3）195 W，总计 1690 W。初始温度与入口水温均为 25°C。

- **流动**：中间第 8..21 层内约 22 mm 宽的六道主直管、五个半圆 U 弯。六次折返的终点在左侧，因此增加网格解析的顶部出口集流段，接至右上出口。对整板压力矩阵施加固体零流动约束，用 GPU PCG + Classical AMG 求解 Darcy 压力势，基于同一组控制面通量构造速度和热输运。
- **热过程**：默认固定使用已实测的 **DENSE_1024**（FGMRES + Classical PMIS / JACOBI_L1，插值最多 2 项，粗网格阈值 1024，稠密 LU）。40 × 5 s 后向欧拉，谐均面导热与守恒一阶迎风对流。100 s 时流量从 0.035 kg/s 提升到 0.070 kg/s，替换系数后重新 setup，随后复用层级。当前上游绑定未暴露 resetup，采用 `replace_coefficients + setup`。
- **停泵对照**：相同材料和网格、独立从 25°C 开始，20 × 10 s；流速与端口热通量为零，冷却液保持静止。不是把水替换为空气的模型。
- **单核 CPU**：SciPy BiCGSTAB + Jacobi，求解与 GPU 第一热步完全相同的矩阵、右端及容差；默认 12 s 预算。若未收敛，明确保存残差与状态，不给同精度加速比。40 步 CPU 耗时仅在单步收敛后做线性估算，并非完整 CPU 实测。

每次 GPU 求解均检查独立真残差；另检查离散局部/全局质量守恒，以及输入热量 = 储热 + 出口焓流。所有时间均来自真机；保留完整 40+20 个物理时间步，不增加空转或假计时。展示温度是板上电芯**接触面温度**，不包含电芯内部热容、电化学热失控、湍流分离或沸腾；90°C 仅作图中示意警戒线。

结果：
- `results/ev_battery_cooling_dashboard.png`：2400 × 1680、160 dpi，压力/流向、24 块热源温度、时间曲线及厚度剖面四宫格。
- `battery_cooling_results.json`：几何、求解配置、每步时间/残差、CPU 对照、质量和能量核验、库哈希。

不保存大体积 `.npy` 中间场。实际真机成绩以 JSON 为准。
