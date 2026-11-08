# CHIFENG-ESDF v3 · 一致性修订版

先读[统一任务书](CHIFENG_ESDF_V3_UNIFIED_TASKBOOK.md)、[决策登记](RESEARCH_DECISION_LEDGER.md)、[冲突审计](TASKBOOK_CONTRADICTION_AUDIT.md)和[变更记录](DECISION_CHANGELOG.md)。随后从 [预检报告](FINAL_PREFLIGHT_REPORT.md)、[决策登记](DECISION_AND_BLOCKER_REGISTER.md) 和 [正式命令](FORMAL_RUN_COMMANDS.md) 开始审阅。唯一实际原件来自桌面已登记工作簿。运行身份使用 DATA_MANIFEST.json、固定 B2 和候选表哈希，读取仅限 334 个授权日期。包内包含日期清单和汇总，完整原件留在原位。

v3 沿用 v2 的 VE 数学、模型参数规模、独立分类器、目标日标签、权重和采样机制。改用 L+96 原生双分辨率样本、当前小时因果天气映射、跨日预测窗口、两套 Scaler、三个独立 TCN，以及逐阶段身份绑定。模型和统计接口用合成数据验收。只回归本次修订涉及的入口。首轮固定 L=96，配置与顺序分区已确定，ABC 执行仍待批准。GPU 实测及推算见 RESOURCE_BUDGET.md。

环境为原位 Python 3.10、torch 2.2.2+cu121、NumPy 1.26.4 和 SciPy，精确版本见 MODEL_IDENTITY_MANIFEST.json。包内不含模型权重或真实数值序列。


See [repository migration notes](../../docs/audits/IMPLEMENTATION_AUDIT_INDEX.md).
