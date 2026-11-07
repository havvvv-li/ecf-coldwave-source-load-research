# 赤峰CHIFENG-ESDF完整科研接续包｜2026-11-07

## 一、用途

这是**研究决策和上下文交接包**，用于把关于ECF样本定义、Lu分类器引导生成、三目标源荷联合扩散、Cold-Val候选、15分钟H=1预测设计、L+96生成—增强对接、双Scaler、质量与效用检验、GPU成本与审批边界的多轮讨论完整保留下来。

本包**不包含**：赤峰原始数据、B2正式ECF ZIP、v1/v2扩散模型真实源码ZIP、Lu版权论文PDF、正式模型权重或真实实验指标。这里记录的Windows资产路径及SHA来自既有讨论/交付摘要，应由本地Codex或经上传后重新校验，不能仅凭本文件推断已经访问。

## 二、每个文件负责什么

| 文件 | 作用 | 阅读顺序 |
|---|---|---:|
| `LATEST_RESEARCH_STATE.md` | 2—3分钟状态速览，当前正在做什么 | 1 |
| `RESEARCH_DECISION_LEDGER.md` | **长期权威决策登记**：FROZEN / CANDIDATE / UNRESOLVED / SUPERSEDED | 2 |
| `CHIFENG_ESDF_FULL_RESEARCH_HANDOFF_20261107.md` | 科研主线、数据与文献、实现历史、数学、接口、实验矩阵、风险、后续工作 | 3 |
| `HISTORICAL_CORRECTIONS_AND_RISKS.md` | 逐项记录过去跑偏或互相矛盾的建议及正确替代方案 | 4 |
| `NEW_CHAT_START_PROMPT.md` | 复制给新对话的直接接续指令 | 随包使用 |
| `FILE_SHA256_MANIFEST.csv` | 本交接包文件哈希 | 校验 |

## 三、优先级与工作制度

遇到文本冲突时：**研究者后续明确新授权 / B2正式ECF数据规则 > 本包Ledger FROZEN > FULL交接中的详细候选 > 历史助手建议/废弃任务书**。Ledger里尚未冻结的候选不能被Codex自动执行为真实拟合；本包不能取代实际源代码与数据校验。

每次形成新决定：

1. 在`RESEARCH_DECISION_LEDGER.md`增加决策ID、状态、日期、旧新内容及影响范围；
2. 更新`LATEST_RESEARCH_STATE.md`现状、阻断和下一步；
3. 如影响接口/科研协议，同步修改完整交接及测试，记录版本；
4. 再向Codex下达一次性完整指令，要求保留原文件、给差异、SHA、正式运行前停机。

禁止只修改v3某一节，却保留其他章节冲突要求。尤其须删除“生成样本必须严格重算三日ECF才算合格”的错误条款。

## 四、关键历史本地资产及文件定位

- B2正式ECF：`[本机路径已移除]`；SHA256 `48379ff997df5f5d245d314e3b0f661ad7f9a026e70ca38378feb33cfe5e7b0c`。
- Cold-Val候选：`[本机路径已移除]`；SHA256 `6a6af5b78749ade411bb4068379498ac6c4bff23294f2d32a316f902bfcb4094`。
- 生成v1原型：`[本机路径已移除]`；SHA256 `18c7feed907a9db36c0b64bdfb7d44074031136841947889cfc015554cbc513b`。
- 生成v2 VE正式前预检：`[本机路径已移除]`；SHA256 `50e0ec1ad0cbfdba7046605a43af6e6b4b08dc15585f8b2c42a9aa63959079b3`。
- Lu官方固定代码：`https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting`，commit `0036608424c12597a4dbebf564842593831d0b54`。
- Lu正文及Supplementary PDF、两篇师兄论文：需从原对话上传或已授权本地路径读取；本包只交接经过讨论的文献结论，论文PDF不包含。

## 五、当前唯一合理的接续动作

基于已交付v2，开展一份**修正过的v3增强—15分钟H=1预测一体化实现**：按Ledger统一消除旧ECF强制复算冲突；完成七L预测接口、天气当小时假设、L+96双分辨率生成、重复采样公平对照、两Scaler、Cold-Val/Final Test权限隔离、完整身份审批、合成验收与真实开发只读预检、RTX3050有界资源预算。Codex一次性实现到正式真实拟合前停下；然后研究者与ChatGPT审阅，先明确方案B/历史读取权限/L/预算再给真实训练授权。

**再次强调：截至2026-11-07，没有正式真实生成样本的预测增强结果；不要编造提升幅度，不要声称已冻结L或已授权GPU正式训练。**
