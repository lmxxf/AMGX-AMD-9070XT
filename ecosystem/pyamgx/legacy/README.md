# 历史参考（不属于当前 Linux 安装链路）

- `hip_heat80_shared.json`：昨晚 Windows WDDM 的 80³ 热传导完整计时与配置，供同机对比。
- `windows_official_tests_after_guard_fix.xml`：18 项非 CuPy 测试通过；原始 XML 同时记录了两个 CuPy 文件收集错误，不能当作整套无错误通过。
- `windows_*hardware.json`、`windows_source_audit.json`、`windows_setup.patch`：Windows 环境与上游构建补丁溯源。该补丁不用于 Linux。
- `cuda_heat80_aggregation.json`：历史 Spark CUDA 对照，算法不同，不用于 Linux/Windows 加速比。

重复构建元数据、中间失败快照、旧复现脚本和重复日志已移除。当前结果与入口请看上一级 README。
