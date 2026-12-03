# ECF 历史科研资产与独立审阅索引

本目录保存已发布的 ECF 历史实验资产、复核数据和独立审阅结果。它是历史审阅专题，不替代仓库根目录的活动工程协议、源码或决策登记。

## 当前审阅版本

- [A3→B5 V3.1 只读兼容性审计任务书 V1.0](A3_B5_V31_READONLY_COMPATIBILITY_AUDIT_V1.0.md)：研究者已批准 C1–C4 一次性审计，尚未执行；不授权训练。源 P0 包以其原始提交 adf5456518e590b3fbbc644fa18f3efe03a65017 的 SHA 清单为准，后续交接更新不作为原包字节核验依据。

- [P0 只读综合诊断](P0_READ_ONLY_DIAGNOSTICS_20261203/P0_COMPREHENSIVE_REPORT.md)：Persistence、动态/路径归因与 A3 权重覆盖已完成。
- [P0 独立科研审阅](ECF_P0_INDEPENDENT_SCIENTIFIC_REVIEW_20261203.md)：接受 P0 只读证据，明确 A3 的目标差异、H3 门控边界及 A3→B5 下一步兼容性审计。

- [独立科研审阅 V1.0](ECF_INDEPENDENT_SCIENTIFIC_REVIEW_V1.0.md)：A3、O4、H2/H3、WCSL 和增强实验的结果、实现、限制与研究判断。
- [审阅决策与下一阶段任务 V1.0](ECF_REVIEW_NEXT_STEPS_V1.0.md)：冻结判断、P0 只读诊断工作包及后续实验决策门。
- [历史结果复核](ECF_HISTORICAL_RESULT_REVIEW.md)：原历史结果摘要，已补充发布后的口径。
- [中期汇报候选材料](ECF_MIDTERM_PRESENTATION_CANDIDATES.md)：可展示结果与表述边界。
- [完整归档收尾回执](ECF_COMPLETE_RESEARCH_ARCHIVE_CLOSEOUT_20261203.md)：文件、字节、SHA256、独立下载和复算记录。
- [归档授权与任务书](ARCHIVE_AUTHORIZATION_V2_20261203.md)：历史资产发布的原始范围和限制。

## 原始复核数据

- [标准化复核包](review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/README.md)
- [数据字典](review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/DATA_DICTIONARY.md)
- [实验身份及边界](review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/EXPERIMENT_PROTOCOLS.md)
- [复算指南](review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/REPRODUCTION_GUIDE.md)
- [Checkpoint 与配置索引](review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/CHECKPOINT_AND_CONFIG_INDEX.csv)
- [远端复算结果](publication/REMOTE_INDEPENDENT_RECOMPUTATION.json)
- [逐点原值核验](publication/EXACT_SOURCE_VALUE_VERIFICATION.json)

## 研究边界

- 本次审阅输入为 `653c2ac91a14553170cbcdbcd5ca95fbb57b80cb`，审阅报告与后续决策已提交到同一活动分支的后续 Commit。
- 本目录的历史资产和结论不改变原 ESDF 活动模型、活动任务书或根目录研究决策。
- 根目录 `LATEST_RESEARCH_STATE.md` 和 `CODEX_WORK_STATUS.md` 仍是 2026-11-08 的工程状态快照；本专题不覆盖它们。当前工程状态必须以重新核对的活动协议、分支 HEAD 和执行记录为准。
- 历史任务书仅说明原任务的边界，不构成本轮或后续任务的自动执行授权。
- Final Test 持续封存；历史审阅和 P0 建议均不允许访问。
- 当前结论：A3 为最有说服力的历史方法结果；O4/H2/H3 属于有限的机制探索；WCSL 尚未证明稳定的下游增强收益。
- P0-A/B/C 已完成，提交独立科研审阅；未自动进入后续机制训练或兼容性审计。

- [A3→B5 兼容性独立审阅（2026-12-03）](A3_B5_V31_COMPATIBILITY_INDEPENDENT_REVIEW_20261203.md)：接受审计；待批准最小工程准备，正式训练未授权。
