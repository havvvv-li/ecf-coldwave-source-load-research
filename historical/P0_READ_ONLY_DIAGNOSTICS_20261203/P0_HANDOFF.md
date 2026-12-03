# P0 交接

P0_A_B_C_COMPLETE / INDEPENDENT_SCIENTIFIC_REVIEW_COMPLETE / A3_B5_COMPATIBILITY_AUDIT_NEXT / FORMAL_TRAINING_NOT_AUTHORIZED / FINAL_TEST_SEALED。

主入口：
- [P0 综合诊断报告](P0_COMPREHENSIVE_REPORT.md)
- [P0 独立科研审阅](../ECF_P0_INDEPENDENT_SCIENTIFIC_REVIEW_20261203.md)

独立审阅接受 P0-A/B/C 的只读结果。核心判断：
1. Persistence 的时间支持完整，但可用性限定在零延迟读数假设。
2. A0/A3 的功率 MAE 优于 Persistence；A3 的 Wind 收益最稳定，PV 有 Seed 反转；功率水平收益与 15 分钟差分动态收益分离。
3. H3 是 P4 条件化有界残差门控，不是快慢递推状态；Private/Shared 路径贡献具有目标差异。
4. A3 权重实际曝光与冻结权重份额基本一致，但 1–2 月权重集中；Train 误差仅有 30/262 日配对。

已知缺口：实际量测发布延迟日志、232 个 Train 日误差、各路径干预的逐点动态输出、独立事件阶段标签及功率单位认证。缺口不否定已完成的 P0，但限制相应结论强度。

下一步优先为 A3→B5 只读兼容性审计：锁定 V3.1 B5 的 342 个合法 Train 目标，核验 T/C/R 覆盖并重新规划 Train-only 权重、ESS 和分布。旧 A3 的 262 日权重不得直接复用。审计通过后另行决定是否批准 B5-A3-TCR 双 Seed 训练。

P0 已停止。本交接不授权 Fit、Forward、Generation 或 Final Test 访问。
