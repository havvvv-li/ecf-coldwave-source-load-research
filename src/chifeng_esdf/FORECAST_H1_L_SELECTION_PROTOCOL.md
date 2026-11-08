# 首轮历史长度与预测评估

历史七 L 对照保留在 e147aac 的同名文档和 forecast_evaluate.compare_lengths。首轮固定 L=96（24小时），作为设计选择，无最优性结论。L=192 可作后续敏感性。固定独立 TCN 架构、H=1、S=1、Ordinary Val 选轮和 Cold-Val 事后评价，四个增强臂共用真实 Train ForecastScaler。
