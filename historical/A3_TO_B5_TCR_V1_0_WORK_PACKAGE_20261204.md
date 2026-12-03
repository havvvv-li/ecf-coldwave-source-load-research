# A3→B5 T/C/R 监督权重迁移工作包（2026-12-04）

旧 A3 的历史协议、源码与资产仍以本仓库 `historical/experiments/A3/` 及 `historical/assets/` 为准。独立研究已确认旧 A3 的 DirectTCN、24h前一日功率输入、L1损失、262日Train、Batch40/2000步有放回采样，与 PRDFA V3.1 B5 的S1-Level+CARRY、42h历史功率/气象输入、MSE、342日Train、Batch16/100 Epoch存在实质差异。

当前迁移只复用 A3 的 Train-only 连续 T/C/R 逐日监督权重，在 B5 原生架构与配方内验证，不声称完整复现旧 A3。研究者已批准一次性工程准备；正式Fit尚未授权。

- PRDFA工作包：[B5-A3-TCR V1.0 START HERE](https://github.com/havvvv-li/PRDFA-CfN-Cold-Source-Load-Forecasting/blob/89c1995fc488bb9f3af74ee04d6e19bce82cb6a6/06_workpackages/v3.1/WP_B5_A3_TCR_V1.0/START_HERE.md)
- Codex一次性工程准备：[任务指令](https://github.com/havvvv-li/PRDFA-CfN-Cold-Source-Load-Forecasting/blob/89c1995fc488bb9f3af74ee04d6e19bce82cb6a6/06_workpackages/v3.1/WP_B5_A3_TCR_V1.0/CODEX_ONE_PASS_ENGINEERING_PREP.md)
- PRDFA A3→B5只读兼容性审计：[审计报告](https://github.com/havvvv-li/PRDFA-CfN-Cold-Source-Load-Forecasting/blob/89c1995fc488bb9f3af74ee04d6e19bce82cb6a6/11_reviews/v3.1/A3_B5_COMPATIBILITY_AUDIT_20261203/REPORT.md)
- PRDFA独立科研审阅：[审阅报告](https://github.com/havvvv-li/PRDFA-CfN-Cold-Source-Load-Forecasting/blob/89c1995fc488bb9f3af74ee04d6e19bce82cb6a6/11_reviews/v3.1/20261203-A3-B5-COMPATIBILITY-INDEPENDENT-REVIEW.md)

不增加A3-L1或历史输入消融；这些若有必要，另立工作包。Final Test保持SEALED。
