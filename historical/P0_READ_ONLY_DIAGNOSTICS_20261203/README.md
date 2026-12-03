# ECF P0 只读诊断

输入 HEAD f823b86ccdefb6282d56c734c88c7518864cbc02。

先读 [综合报告](P0_COMPREHENSIVE_REPORT.md)，再按 A_PERSISTENCE、B_DYNAMIC、C_A3_COVERAGE 中的指标表复核。四张图仅用于说明水平与动态误差分离、路径干预、权重覆盖和门控状态。SOURCE_INPUT_MANIFEST 保留原始 source_asset_id 与实际读取文件 SHA256。PARAMETERS 定义补充统计口径。

在现有仓库根执行以下命令即可复算，依赖 numpy、pandas、matplotlib。所有脚本只读取固定 CSV/NPZ，不导入生产模型。

~~~powershell
python -B historical/P0_READ_ONLY_DIAGNOSTICS_20261203/scripts/analyze.py
python -B historical/P0_READ_ONLY_DIAGNOSTICS_20261203/scripts/figures.py
python -B historical/P0_READ_ONLY_DIAGNOSTICS_20261203/scripts/report.py
~~~

重新导出会更新本包的补充产物，历史原件保持原身份。完整性检查见 SHA256SUMS.txt 和 ACCEPTANCE.json。Fit、Forward、Generation、Final Test access 均为 0。
