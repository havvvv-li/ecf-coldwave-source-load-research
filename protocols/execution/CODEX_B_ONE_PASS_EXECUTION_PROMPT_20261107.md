# Codex B 一次性执行指令：ECF科研私有GitHub仓库建立、完整资产迁移、安全审计、发布及新对话接续

**任务编号：** ECF-REPO-BOOTSTRAP-20261107  
**执行窗口：** Codex B  
**目标仓库：** `havvvv-li/ecf-coldwave-source-load-research`  
**可见性：** 必须 Private  
**任务模式：** 单次完整执行，不拆成多轮零散任务  
**依据：** 随附的 `ECF_GITHUB_REPOSITORY_INITIALIZATION_AND_MIGRATION_TASKBOOK_20261107.md` 是详细制度与目录规范；本文件补齐输入资产、优先级、迁移边界和一次性执行要求。两者必须一起执行。

---


## 0.1 本次输入总包说明（优先阅读）

研究者提供的 `ECF_GITHUB_REPOSITORY_COMPLETE_CODEX_B_INPUT_20261107.zip` 已将本任务所需的初始化任务书、研究接续包、ECF三数据集交接包、v2/v3交付、B2结果、Cold-Day候选表、B1审阅包和补证包集中放在 `01_INPUT_ASSETS/`。如你收到的是这个总包，**不需要再向研究者逐个索要同一批文件**。先解压总包，再按 `INPUT_ASSET_REGISTER_20261107.csv` 校验全部输入。

总包内的ZIP是研究来源资产，不等于允许原样上传到GitHub。仍须逐个解压、逐文件审查、按白名单迁移。若总包中的某个文件CRC或SHA256不符，隔离该文件并报告，不得静默替换。

## 0. 本轮任务目标与授权

研究者授权你在本轮一次性完成：

1. 本地资产盘点及输入文件完整性核验；
2. 新建独立本地仓库工作区；
3. 建立完整目录和长期治理入口；
4. 迁移研究背景、决策登记、ECF数据审计、v2/v3源码及测试、非敏感结果和证据；
5. 完成资产白名单、排除清单、许可证、安全、路径、Git历史和大文件审计；
6. 创建 `havvvv-li/ecf-coldwave-source-load-research` 私有GitHub仓库；
7. 首次提交、推送、分支和Tag建立；
8. 远端独立回读、文件与SHA256核验；
9. 生成新ChatGPT对话接续入口和Codex A/B工作状态入口；
10. 交付完整发布报告、清单和可恢复的本地仓库。

**本轮不需要等待研究者分阶段批准。** 按下文一次性完成所有可执行工作。若某项因缺少GitHub权限、输入文件缺失、许可证不明或安全风险不能完成，不得编造结果；先完成其余安全工作，并在最终报告中准确列为BLOCKER/USER_ACTION_REQUIRED。不得因此把仓库设为Public或上传未经审核文件。

本轮明确不授权：
- 真实扩散训练、正式生成、预测拟合；
- Final Test数据或标签读取；
- 修改B2正式结果、原始数据或旧COLDWAVE/G05；
- 将v3标记为共同接受或冻结；
- 上传原始天气/源荷数据、Test数据、凭据、身份映射或未获再分发许可的第三方材料。

## 1. 输入资产：研究者应一次性提供的文件

所有输入先放入本地暂存目录：

`[本机路径已移除]`

如果文件已在已知项目目录中，可直接读取原路径，但必须将实际使用路径登记到 `ASSET_INVENTORY.csv`。如果附件可直接读取，也可从附件读取。不要因为路径不存在就假设文件不存在；先在指定项目目录及用户明确提供的下载/附件目录内有限搜索。禁止无边界扫描整个磁盘。

### 1.1 必须输入（核心）

| 文件 | SHA256 | 用途 | 迁移策略 |
|---|---|---|---|
| `ECF_GITHUB_REPOSITORY_BOOTSTRAP_20261107.zip` | `5f60a0acf6197b59dc78129eac9994f69bff8a39482351b02311d3473c25de1b` | 仓库初始化任务书和原始Codex指令 | 解压阅读；迁移任务书/制度文档，不能把启动包本身作为唯一仓库内容 |
| `CHIFENG_ESDF_RESEARCH_CONTINUATION_20261107.zip` | `4b618a1c0e4c3d72b3e71f7dbfc4a5ff4e9a3f7ede0dfa8980dc61bfc8cf9ce4` | 赤峰ESDF完整研究背景、历史讨论、决策、纠错和新对话入口 | 必须阅读并迁移核心Markdown；旧状态标注为历史，生成v3之后的新状态 |
| `ECF_NEW_CHAT_RESEARCH_HANDOFF_20261106(1).zip` | `f93b998a51ee294d3853e768745f36a4727ac027aef89a935cb4b04c5cb7b841` | ECF总体研究背景、辽宁/赤峰/辽阳三数据集、v0.2协议、Lu补充材料及论文/代码差异 | 必须阅读；迁移非敏感研究Markdown和协议。Supplementary PDF只在许可证允许时再分发；否则保留官方链接和本地引用说明 |
| `09_CHIFENG_ESDF_V3_RECONCILED_20261107.zip` | `7ce2d3db9cfa5a36a97b7d33e9fd85387c58c8a0f8411d90a4b50279cad18203` | 当前最新v3任务书、源码、测试、真实只读预检、资源预算和运行入口 | 当前工程审阅基线；必须迁移任务书、源码、测试和安全可共享证据，v3状态为READY_FOR_REVIEW |
| `07_CHIFENG_ESDF_FINAL_PRETRAIN_V2_20261107.zip` | `50e0ec1ad0cbfdba7046605a43af6e6b4b08dc15585f8b2c42a9aa63959079b3` | v3继承的v2扩散实现、U-Net、VE/PC、合成验收和资源证据 | 必须检查并迁移必要源码、测试、报告；与v3重复代码不得多份无说明重复放置，需写IMPLEMENTATION_LINEAGE |
| `ecf_b2_formal_20261106.zip` | `48379ff997df5f5d245d314e3b0f661ad7f9a026e70ca38378feb33cfe5e7b0c` | B2六个数据版本的正式ECF结果、标签、T05、代码身份和独立核验 | 必须阅读；逐文件审查。可迁移正式报告、非敏感结果表、ECF源码/测试和manifest；任何原始数值、敏感字段或可反推私有数据的文件先排除 |
| `CHIFENG_COLD_DAY_VALIDATION_CANDIDATES_v1.csv` | `6a6af5b78749ade411bb4068379498ac6c4bff23294f2d32a316f902bfcb4094` | 赤峰原Test 11个寒潮日及方案A/B随机候选分配 | 必须迁移，保留为候选记录，不得自行冻结方案B |

### 1.2 强烈建议输入（数据溯源与补证）

| 文件 | SHA256 | 用途 | 迁移策略 |
|---|---|---|---|
| `ECF_B1_REVIEW_PACKAGE_20261106.zip` | `e6a3a8e93b7301def5c7bf3fe143da7ce4a59b46b96065f3e7bd9e90b3e4fe41` | B1数据溯源审计、三数据集质量报告、历史证据及源代码/路径线索 | 必须作为审计来源阅读；不得整包盲目上传。含`*.local.json`、绝对路径、历史仓库代码和本地配置，逐文件筛查后只迁移安全报告/必要摘要 |
| `ECF_B1_TARGETED_SUPPLEMENT_20261106.zip` | `134c5fd05b17f8ed0ed73a86b9b2eb82fd3de36f14b17e220f3ed9f259378586` | B2前定向补证、数据有效性、ERA5、辽阳质量审计和23项合成测试证据 | 阅读并逐文件分类；只迁移非敏感报告、可公开的汇总和经审查源码/测试，不得直接整包上传 |

### 1.3 论文文件（阅读来源，不默认上传）

若本机可访问，可用于文献登记和来源核对：
- Wang等（2025）CGAN源荷场景生成论文PDF；
- Zhang等（2025）MS-CGDM图扩散论文PDF；
- Lu等（2026）论文及Supplementary Information。

**论文PDF不默认上传GitHub。** 在仓库中保存题录、DOI/官方链接、文献笔记、公式对照和版权/许可证状态即可。不得将论文完整PDF或Supplementary文件复制到远端，除非明确具有再分发许可。

### 1.4 输入缺失规则

- 必须输入若缺失：检查已知本地项目目录和用户提供的inputs目录；若仍缺失，记录`MISSING_INPUT`及影响，继续可完成的任务，不伪造内容。
- 不能将ChatGPT会话附件路径假设为Codex本机可见路径。
- 不要反复中断向研究者询问可通过有限搜索或附件检查确认的文件。
- 最终报告必须列出每个输入的实际路径、字节数、SHA256、读取状态、迁移状态及排除原因。

## 2. 文件优先级与冲突处理

研究背景和执行协议必须分层，不可简单按文件新旧全部覆盖：

1. 研究者明确确认的科研决定；
2. B2正式ECF结果、标签和输入身份；
3. v3统一任务书及v3研究决策登记（当前工程协议主依据）；
4. v3代码、测试、真实预检及资源证据（证明当前实现状态）；
5. v2代码和验收（用于继承关系和历史实现追溯）；
6. `CHIFENG_ESDF_RESEARCH_CONTINUATION_20261107.zip`（完整研究思路与历史决策）；
7. `ECF_NEW_CHAT_RESEARCH_HANDOFF_20261106(1).zip`（三数据集、ECF识别及Lu论文/代码背景）；
8. B1审计包和补证包（数据溯源证据）。

若发现冲突：
- 不得静默选择；
- 在`SOURCE_CONFLICT_REGISTER.csv`登记两侧原文、来源、时间、影响及推荐处理；
- 研究者已明确确认的决定优先；
- 未决事项保持UNRESOLVED；
- 不得把建议升级成FROZEN。

当前v3状态必须保持：
`READY_FOR_REVIEW / FORMAL_TRAINING_NOT_STARTED / NO_FORMAL_TRAINING_AUTHORIZATION`。

## 3. 一次性执行流程

请在一次Codex任务中连续执行以下步骤，最终统一交付，不要每完成一小步就等待用户回复。

### A. 输入盘点和哈希核验
- 解压到只读输入区；
- 校验上表SHA256；
- 对每个ZIP核验CRC；
- 生成`ASSET_INVENTORY.csv`；
- 生成`INPUT_VALIDATION_REPORT.md`；
- 保留原始输入文件不改写。

### B. 建立本地仓库
本地工作目录：
`[本机路径已移除]`

暂存目录：
`[本机路径已移除]`

输入目录：
`[本机路径已移除]`

不要在`ECF_DATA_ROOT`或旧COLDWAVE仓库内部执行`git init`。

### C. 创建目录和长期治理入口
严格执行随附初始化任务书中的目录结构。至少创建并互相链接：
- `RESEARCH_CONTINUATION_START_HERE.md`
- `README.md`
- `LATEST_RESEARCH_STATE.md`
- `RESEARCH_DECISION_LEDGER.md`
- `CODEX_WORK_STATUS.md`
- `DECISION_CHANGELOG.md`
- `REPOSITORY_ASSET_POLICY.md`
- `CONTRIBUTING_RESEARCH.md`
- `NEW_CHAT_START_PROMPT.md`
- `ASSET_INVENTORY.csv`
- `UPLOAD_ALLOWLIST.csv`
- `EXCLUSION_REGISTER.csv`
- `LICENSE_REGISTER.csv`
- `SOURCE_CONFLICT_REGISTER.csv`
- `IMPLEMENTATION_LINEAGE.md`
- `SHA256_MANIFEST.csv`

入口必须说明：GitHub仓库不包含原始数据和模型权重；新ChatGPT对话必须通过已授权GitHub连接器实际读取入口文件，不能假设自动拥有仓库上下文。

### D. 资产迁移与版本关系
- 研究完整接续包与ECF总体交接包都必须读取，不能只读赤峰ESDF交接包。
- B1审计包、B1补证包、B2结果包作为来源证据逐文件筛查。
- v2/v3源码逐文件比较，确定唯一当前源码位置；保留版本来源和差异记录。
- 旧接续包中的状态文件不可直接覆盖当前状态；将其保留在`docs/handoffs/dated/`或`archive/handoff_packages/`，在根入口中说明为历史快照。
- v3统一任务书、v3决策登记及当前证据应在活动分支保留为当前审阅版本。
- 不得因迁移而改写原始ZIP；如果原始快照完整保留，先做安全检查，必要时仅在私有GitHub上存储经审核的非敏感源码/文档快照，不要上传包含被排除文件的原始ZIP。

### E. 安全、许可证和质量审计
必须检查：
- 原始天气/源荷值和Test值；
- 身份映射和设备/站点敏感信息；
- API Key、Token、密码、Cookie、私钥；
- `.env`和本地配置；
- 个人用户名、绝对路径和本机目录；
- 日志中可能出现的真实数值或凭据；
- 第三方代码及许可证；
- 论文和Supplementary再分发许可；
- 大文件、模型权重、缓存和重复ZIP；
- Git提交历史中的敏感文件（不能只扫描工作树）。

B1审计包明确含有本地路径配置文件及历史代码参考，不能整包原样上传。B2结果包也不能盲目整包上传，必须逐文件核对字段。所有不能确定安全性的文件默认排除并写明理由。

### F. 仓库发布
- 核验GitHub CLI/连接器登录身份确为`havvvv-li`。
- 检查目标仓库是否已存在；若已存在，不覆盖、不删除、不强推，先核对并安全接续。
- 创建Private仓库，不能Public。
- `main`仅放治理入口、研究背景及经过审阅可共享的稳定档案。
- `research/chifeng-esdf-active`放当前v3 `READY_FOR_REVIEW`活动资产。
- 创建Tag：`handoff-20261107-v3-ready-for-review`。不得使用`approved`或`frozen`。
- 不把本地凭据嵌入remote URL、脚本或日志。
- 采用小而可审阅的Commit；记录每个Commit用途。
- 允许在同一轮完成全部Git操作，但不能绕过安全检查。

### G. 远端回读
- 从GitHub远端独立clone到新的临时目录；
- 核对Private可见性、Owner、repo名、默认分支、活动分支、Tag、HEAD；
- 核对关键入口、任务书、源码、测试、manifest和SHA256；
- 对关键文件执行远端内容回读和哈希比较；
- 检查GitHub连接器是否能读取该仓库；如需用户在ChatGPT设置中授权，标记`CONNECTOR_ACCESS_PENDING_USER_ACTION`，不得声称连接器已自动可读。

### H. 新对话接续入口
创建可直接复制的新对话Prompt，要求新对话：
1. 先读`RESEARCH_CONTINUATION_START_HERE.md`；
2. 再读最新状态、决策登记、Codex状态；
3. 核对HEAD/分支/Commit；
4. 阅读v3当前任务书、预检、实现和测试；
5. 独立审阅v3，不重复开发；
6. 先汇报PASS/CONDITIONAL PASS/BLOCKER及下一步；
7. 不读取Final Test、不启动训练；
8. 每次决策更新登记。

### I. 最终交付
生成并保存：
- `TASKBOOK_EXECUTION_REPORT.md`
- `REPOSITORY_PUBLICATION_REPORT.md`
- `ASSET_INVENTORY.csv`
- `UPLOAD_ALLOWLIST.csv`
- `EXCLUSION_REGISTER.csv`
- `LICENSE_REGISTER.csv`
- `SOURCE_CONFLICT_REGISTER.csv`
- `SECRET_SCAN_REPORT.md`
- `GIT_HISTORY_AUDIT.md`
- `IMPLEMENTATION_LINEAGE.md`
- `SHA256_MANIFEST.csv`
- `NEW_CHAT_START_PROMPT.md`
- 本地仓库路径及远端clone核验记录。

## 4. 仓库分支与状态管理

- `main`：治理入口、已审查研究背景和可共享稳定档案；
- `research/chifeng-esdf-active`：v3审阅及后续赤峰工作；
- 重要交接用明确日期Tag；
- 不将`READY_FOR_REVIEW`误标为`JOINTLY_ACCEPTED`或`FROZEN`；
- Codex B完成上传后，`CODEX_WORK_STATUS.md`应标记：
  `REPOSITORY_BOOTSTRAP_COMPLETE / V3_READY_FOR_JOINT_REVIEW / NO_FORMAL_TRAINING_AUTHORIZATION`；
- Codex A状态若未知写`NOT_REPORTED`，不能编造。

每次后续工作都需更新决策登记、最新状态、Codex工作状态和变更日志。

## 5. 完成标准

只有以下各项有真实证据才能标记完成：

- `INPUT_ASSETS_HASH_VERIFIED`
- `LOCAL_REPOSITORY_READY`
- `ASSET_MIGRATION_AUDITED`
- `SECRET_SCAN_PASS`
- `LICENSE_REVIEW_COMPLETE`
- `GIT_HISTORY_AUDIT_PASS`
- `PRIVATE_REMOTE_CREATED`
- `INITIAL_COMMIT_PUSHED`
- `REMOTE_CLONE_VERIFIED`
- `KEY_FILES_SHA256_VERIFIED`
- `CONTINUATION_ENTRY_READY`

若某项因权限或输入缺失未通过，清晰标记BLOCKED，不影响报告其他已完成工作。

最终状态示例：
`PRIVATE_REPO_CREATED / ASSET_AUDIT_PASS / INITIAL_ASSETS_PUSHED / REMOTE_READBACK_PASS / CONTINUATION_ENTRY_READY / V3_READY_FOR_JOINT_REVIEW / FORMAL_TRAINING_NOT_STARTED`

**完成本任务后停止。不得启动任何真实科研训练、生成或预测拟合。**
