# A3

原始资产按 SHA256 去重保存。ASSET_INDEX.csv 中 archive_path 为仓库根相对路径。encoding=gzip 时解压后与原始 SHA256 一致。通过 review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1 查看标准化指标与逐点 CSV。


## 2026-12-04 A3→B5迁移说明
旧A3实验为V2-D DirectTCN，使用15维目标日气象/日历/太阳几何特征和前一日96×3功率历史；262 Train/9 Cold，L1，Batch40、2000步、有放回采样。PRDFA V3.1 B5则为S1-Level+B5 CARRY，168步（42h）历史功率与历史气象、未来24h Oracle天气；342 Train/12 Cold，MSE，Batch16、100 Epoch。当前研究只迁移A3的Train-only连续T/C/R逐日监督权重，不迁移旧模型/输入/损失/采样配方。PRDFA工作包：[B5-A3-TCR V1.0](https://github.com/havvvv-li/PRDFA-CfN-Cold-Source-Load-Forecasting/tree/86c627a969e6934039824b71e029f0add1e0555c/06_workpackages/v3.1/WP_B5_A3_TCR_V1.0/)。正式训练未授权。
