# ECF 科研长期档案仓库初始化、资产迁移与发布任务书

- **版本**：v1.0
- **日期**：2026-11-07
- **执行对象**：Codex B
- **项目**：ECF 寒潮日识别与赤峰三目标联合扩散生成增强研究
- **建议仓库名**：`ecf-coldwave-source-load-research`
- **仓库可见性**：Private（必须）
- **任务性质**：建立长期科研档案仓库、整理并审核首批资产、生成可持续接续入口、完成安全检查、创建并发布私有 GitHub 仓库。
- **执行原则**：不重新实现 v3，不启动任何正式训练、生成或预测拟合；不修改原始研究资产；不将未经审阅的研究候选标记为冻结决定。

---

## 0. 给 Codex B 的执行总指令

请完整执行本任务书，目标是在本轮完成：

1. 本地仓库候选目录建立；
2. 目录结构与管理规则建立；
3. 现有科研档案、v2/v3交付、B2结果及必要源码/测试的首批资产盘点；
4. 资产白名单、排除清单、许可证与敏感信息审查；
5. 研究入口、最新状态、决策登记、Codex工作状态等长期管理文件建立；
6. 首批资产迁移、去重、索引和SHA256核验；
7. Git历史、`.gitignore`、大文件、秘密信息及路径泄漏检查；
8. 创建新的 **Private GitHub repository**；
9. 将审核通过的首批资产提交并推送；
10. 对远端仓库进行回读核验，确认目录、文件、Commit和哈希一致；
11. 生成新对话启动指令和仓库发布交接报告。

**本任务明确授权创建新的私有GitHub仓库并发布审核通过的首批资产。** 不得创建Public仓库。不得向旧 `coldwave-source-load-dynamics` 仓库推送或修改其分支、标签、历史资产。

若GitHub创建/推送所需授权不可用，完成全部本地准备和审计，准确报告缺少的授权或权限；不得伪造“已发布”。

本任务不授权正式科研训练或数据访问扩张。所有既有数据边界、Test封存边界及v3状态继续有效。

---

## 1. 项目边界与版本优先级

### 1.1 新仓库定位

新仓库只承载当前独立研究主线：

- ECF寒潮日识别与标签构建；
- 辽宁、赤峰、辽阳数据审计及数据版本记录；
- 赤峰2022分类器引导扩散；
- 天气—风电—光伏—负荷三目标联合生成；
- L+96生成接口；
- 15分钟H=1下游预测；
- 生成质量评价、预测增强与消融；
- 研究协议、代码、测试、证据、决策及交接记录。

旧仓库 `havvvv-li/coldwave-source-load-dynamics` 继续承载旧COLDWAVE动力学研究。新旧项目不得合并，不得追溯修改旧仓库G05及其历史资产。

### 1.2 现有资产优先级

发生内容冲突时：

1. 研究者明确确认的决定；
2. B2正式ECF结果、标签和manifest；
3. 最新v3统一任务书与研究决策登记；
4. v3真实预检、实现、测试和证据；
5. v2实现及验收证据；
6. 早期接续包和历史讨论记录。

早期文件必须保留历史价值，但应在入口文件中标记“历史背景/已被更新”，不得覆盖最新决定。

### 1.3 当前工程状态必须如实登记

当前v3状态：

`IMPLEMENTATION_COMPLETE / SYNTHETIC_ACCEPTANCE_PASS / REAL_PREFLIGHT_PASS / FORMAL_TRAINING_NOT_STARTED / AWAITING_JOINT_REVIEW`

这代表：

- v3一致性修订已交付；
- 合成验收及真实只读预检通过；
- 正式扩散训练、正式生成、预测拟合均未启动；
- v3尚待研究者与ChatGPT共同审阅；
- 不能把v3标记为`FROZEN`或`JOINTLY_ACCEPTED`。

---

## 2. 仓库命名与远端设置

### 2.1 建议设置

- Repository：`ecf-coldwave-source-load-research`
- Description：`Research archive and reproducible code for ECF cold-day identification, classifier-guided joint weather-source-load diffusion, and 15-minute forecasting augmentation.`
- Visibility：**Private**
- Default branch：`main`
- 初始化时不要自动生成与本地文件冲突的README或License；优先由本任务统一生成。
- 不添加真实数据、凭据、私有身份映射或未经许可的第三方论文全文。

如建议名称已被占用，可使用：
`ecf-coldwave-source-load-lab`。
必须在报告中记录实际仓库全名和URL。

### 2.2 分支策略

- `main`：已经共同审阅、可作为正式科研档案依据的内容。
- `research/chifeng-esdf-active`：当前v3审阅及后续赤峰研究工作分支。
- `archive/`：只用于必要的历史快照，不随意复制整套重复资产。

**首批上传时的状态处理：**

- 仓库入口、目录规则、历史交接和资产索引可进入`main`；
- 当前v3交付包应在活动分支保留为`READY_FOR_REVIEW`；
- v3不得因上传而被标记为冻结；
- 如果实现、协议和审阅状态尚未共同确认，禁止把其内容宣称为正式科研结论。

首批发布应建立可追溯Commit。若创建Tag，使用例如`archive/initial-import-2026-11-07`，不要使用`v3-final`、`approved`等暗示已冻结的名称。

---

## 3. 必须建立的仓库目录

请采用以下结构；可按实际资产增加子目录，但不得改变核心入口文件名。

```text
ecf-coldwave-source-load-research/
├── README.md
├── RESEARCH_CONTINUATION_START_HERE.md
├── LATEST_RESEARCH_STATE.md
├── RESEARCH_DECISION_LEDGER.md
├── CODEX_WORK_STATUS.md
├── DECISION_CHANGELOG.md
├── CONTRIBUTING_RESEARCH.md
├── REPOSITORY_ASSET_POLICY.md
├── .gitignore
├── .gitattributes
│
├── docs/
│   ├── research/
│   │   ├── FULL_RESEARCH_HANDOFF.md
│   │   └── HISTORICAL_CORRECTIONS_AND_RISKS.md
│   ├── literature/
│   │   ├── LITERATURE_REGISTER.md
│   │   ├── LU_PAPER_CODE_SUPPLEMENT_AUDIT.md
│   │   └── RELATED_WORK_COMPARISON.md
│   ├── audits/
│   │   ├── DATA_PROVENANCE_AUDIT_INDEX.md
│   │   └── IMPLEMENTATION_AUDIT_INDEX.md
│   └── handoffs/
│       └── dated/
│
├── protocols/
│   ├── ecf/
│   ├── datasets/
│   ├── diffusion/
│   ├── generation/
│   ├── forecasting/
│   ├── augmentation/
│   ├── evaluation/
│   └── execution/
│
├── src/
│   ├── data/
│   ├── ecf/
│   ├── diffusion/
│   ├── classifier/
│   ├── sampling/
│   ├── generation/
│   ├── forecasting/
│   ├── augmentation/
│   └── evaluation/
│
├── tests/
│   ├── unit/
│   ├── synthetic/
│   └── integration/
│
├── configs/
│   ├── diffusion/
│   ├── generation/
│   └── forecasting/
│
├── results/
│   ├── summaries/
│   ├── metrics/
│   └── evidence/
│
├── manifests/
│   ├── datasets/
│   ├── artifacts/
│   ├── runs/
│   └── checksums/
│
├── handoffs/
│   ├── codex/
│   └── dated/
│
├── experiments/
│   ├── ecf_identification/
│   ├── chifeng_esdf/
│   ├── forecasting/
│   └── augmentation/
│
└── archive/
    ├── handoff_packages/
    ├── v2/
    └── v3/
```

说明：

- `archive/`只存经审查、确有必要保留的交付快照；避免把同一源码在多个目录重复存储。
- `src/`只放可维护的项目源码，不放原始数据、权重或运行缓存。
- `results/`只放适合共享的摘要、指标和脱敏证据，不放原始Test序列。
- 每个重要资产必须在manifest中记录来源、版本、SHA256、状态和存放位置。

---

## 4. 首批资产迁移白名单

迁移前先盘点本地已有文件。不得凭文件名猜测内容；必须读取目录、清单及文件实际内容。

### 4.1 必须迁移的核心研究文件

从科研完整接续包迁移并更新：

- `LATEST_RESEARCH_STATE.md`
- `RESEARCH_DECISION_LEDGER.md`
- `FULL_RESEARCH_HANDOFF.md`
- `HISTORICAL_CORRECTIONS_AND_RISKS.md`
- `NEW_CHAT_START_PROMPT.md`（更新为仓库入口版）
- 文献登记和Lu论文/源码/补充材料差异审阅
- B2正式结果摘要与数据审计索引
- Codex A/B协作制度和科研决策管理制度（如存在）

不要将旧状态原样复制为当前状态。应保留历史文档，并在新入口标注其生成日期及被哪个更新版本取代。

### 4.2 必须迁移的v3正式审阅资产

以`09_CHIFENG_ESDF_V3_RECONCILED_20261107.zip`为依据，优先迁移：

- `CHIFENG_ESDF_V3_UNIFIED_TASKBOOK.md`
- `RESEARCH_DECISION_LEDGER.md`
- `DECISION_AND_BLOCKER_REGISTER.md`
- `DECISION_CHANGELOG.md`
- `TASKBOOK_CONTRADICTION_AUDIT.md`
- `FINAL_PREFLIGHT_REPORT.md`
- `PREFLIGHT_REVIEW_SCOPE.md`
- `LU_REPRODUCTION_AND_ADAPTATION_MATRIX.md`
- `ECF_THREE_DAY_GUIDANCE_INTERFACE.md`
- `L_PLUS_96_GENERATION_INTERFACE.md`
- `FORECAST_H1_L_SELECTION_PROTOCOL.md`
- `DOWNSTREAM_AUGMENTATION_PROTOCOL.md`
- `GENERATION_QUALITY_EVALUATION_PROTOCOL.md`
- `SCALER_BOUNDARY_PROTOCOL.md`
- `WEATHER_TIME_ALIGNMENT_AUDIT.md`
- `TRAINING_CONFIG.md`
- `RESOURCE_BUDGET.md`
- `FORMAL_RUN_COMMANDS.md`
- `README.md`
- `SHA256_MANIFEST.csv`
- 所有相关源码、测试和必要的evidence。

### 4.3 v2及B2历史依据

迁移或整理以下可共享资产：

- v2扩散核心实现及测试；
- v2合成验收报告；
- v2资源预算；
- B2正式ECF结果报告；
- B2逐日标签、T05口径和敏感性结果的**非敏感摘要/表格**；
- 赤峰Cold-Day候选CSV；
- 相关数据manifest和哈希清单。

v2和B2只作为历史依据，不能覆盖v3当前协议。

### 4.4 源码组织

优先将v2/v3重复源码比较后放入唯一`src/`路径。

- 相同文件：只保留一份，记录其在v2/v3中的来源。
- 不同实现：保留清晰版本或Git历史，不能静默覆盖。
- 若v2与v3有实质差异，增加`IMPLEMENTATION_LINEAGE.md`，记录文件、差异、当前采用版本及理由。
- 测试必须与当前源码版本对应。
- 不能只上传报告而遗漏实际源码，也不能只上传源码而遗漏对应测试。

---

## 5. 严格禁止上传的内容

### 5.1 数据与隐私

禁止上传：

- 辽宁、赤峰、辽阳原始天气工作簿；
- 原始源荷功率数据；
- 真实Train/Val/Cold-Val/Test逐时或15分钟原始序列；
- 原始标签及身份映射中可能识别站点、设备或个人的信息；
- 未脱敏的完整运行日志；
- 本地用户目录、机器用户名、凭据、绝对路径中涉及隐私的内容；
- 任何API Key、Token、密码、私钥、Cookie。

允许上传经过审核的：
- 数据字段说明；
- 变量单位及时间分辨率；
- 数据来源描述；
- 数据SHA256（前提是不暴露敏感文件内容或访问方式）；
- 不包含原始数值的覆盖统计和审计摘要；
- 已批准的manifest。

### 5.2 模型和运行资产

默认不上传：

- 大型模型权重；
- 检查点；
- 缓存；
- 临时预测数组；
- 大型中间张量；
- GPU profile原始dump；
- 重复ZIP；
- 可从源码重新生成的临时文件。

如果某个权重是后续复现不可替代的正式资产，先登记大小、用途、SHA256、许可证及存储位置，再单独评估Git LFS或外部私有对象存储。不得为方便而将其直接塞进普通Git历史。

### 5.3 论文和第三方代码

- 不上传Lu、Wang、Zhang论文完整PDF，除非明确确认有权再分发。
- 上传文献元数据、DOI/官方URL、研究笔记和必要的短引用。
- 第三方源码必须核对许可证、版权声明和原始仓库Commit。
- 未确认许可证的代码不复制进新仓库；记录来源和待确认状态。
- 不因已有本地副本就默认拥有再分发权。

---

## 6. 必须创建的长期管理入口文件

### 6.1 `RESEARCH_CONTINUATION_START_HERE.md`

作为唯一入口，必须包含：

1. 项目目的及范围；
2. 当前研究状态；
3. 阅读顺序；
4. 文件版本优先级；
5. 当前活动分支与最新Commit；
6. 当前Codex工作状态；
7. 已冻结、候选、未决事项链接；
8. Test和真实数据权限边界；
9. 新对话启动指令；
10. 仓库内容不等于原始数据可访问的说明。

### 6.2 `LATEST_RESEARCH_STATE.md`

只保留最新状态，控制在便于快速阅读的长度。至少包含：

- 当前研究目标；
- 当前阶段；
- 已完成工作；
- 最新交付版本和SHA256；
- Codex B状态；
- 当前阻塞事项；
- 下一步唯一推荐工作；
- 训练/生成/预测是否获批；
- Test是否仍封存；
- 更新时间和对应Commit。

### 6.3 `RESEARCH_DECISION_LEDGER.md`

长期唯一决策登记，使用四类状态：

- `FROZEN`
- `CANDIDATE`
- `UNRESOLVED`
- `SUPERSEDED`

每条决定包含：
- ID；
- 日期；
- 决策内容；
- 依据；
- 影响范围；
- 相关任务书/代码/实验；
- 决策者或批准来源；
- 被哪个决定取代（如适用）。

必须明确记录当前关键决定：
- ECF三日标签离线赋给目标日；
- ECF连续数值不直接输入扩散模型；
- 反向扩散不重新计算ECF；
- 生成后不强制ECF复核；
- 不做完整事件隔离；
- 只研究赤峰2022的当前ESDF实验；
- L+96联合样本接口；
- 15分钟H=1、S=1；
- 当前小时天气可用，不人为滞后1小时；
- DiffusionScaler与ForecastScaler分离；
- 随机种子3407和42；
- 持久性预测基准；
- 0x/1x/2x/4x候选增强；
- v3仍为READY_FOR_REVIEW，未冻结。

### 6.4 `CODEX_WORK_STATUS.md`

必须准确记录：

- Codex A当前状态；
- Codex B当前状态；
- 当前任务ID；
- 任务书版本；
- 工作分支；
- 最新Commit；
- 已完成事项；
- 正在执行事项；
- 待审阅事项；
- 是否获得正式训练/生成/预测授权；
- 下一个允许执行的任务。

当前Codex B应记录为：
`V3_DELIVERED / AWAITING_JOINT_REVIEW / NO_FORMAL_TRAINING_AUTHORIZATION`。

不得虚构Codex A仍在工作；未知则写`NOT_CURRENTLY_ASSIGNED / NOT_REPORTED`。

### 6.5 `DECISION_CHANGELOG.md`

每次决策变更记录：
- 日期；
- 原决定；
- 新决定；
- 修改原因；
- 影响文件；
- 影响代码/配置；
- 是否需要重新验收。

### 6.6 `REPOSITORY_ASSET_POLICY.md`

写明数据、代码、模型、论文、日志、凭据和大文件的上传规则，以及版本、分支、Tag和归档规范。

### 6.7 `CONTRIBUTING_RESEARCH.md`

写明：
- 新增实验如何建目录；
- 代码与协议如何关联；
- 如何记录运行身份；
- 如何保存日志和指标；
- 如何生成SHA256；
- 如何更新决策登记；
- 如何提交审阅；
- 未经批准不得冻结或修改Test边界。

---

## 7. 版本与实验资产管理制度

### 7.1 每个正式实验必须有唯一身份

至少记录：

- experiment_id；
- protocol_version；
- source_commit；
- data_manifest_id；
- dataset_hash；
- split_manifest_hash；
- scaler_hash；
- config_hash；
- seed；
- model_checkpoint_hash；
- generation_manifest_hash；
- forecast_config_hash；
- output_hash；
- authorization_id；
- execution_timestamp；
- status。

### 7.2 实验状态

统一使用：

- `DRAFT`
- `READY_FOR_REVIEW`
- `JOINTLY_ACCEPTED`
- `FROZEN`
- `SUPERSEDED`
- `ABORTED`

Codex交付不自动等于共同接受。上传GitHub不自动等于冻结。

### 7.3 Git提交要求

Commit信息采用：

- `docs: ...`
- `protocol: ...`
- `src: ...`
- `test: ...`
- `results: ...`
- `handoff: ...`
- `audit: ...`

禁止把多个无关实验、文档和数据处理混在一个无法追溯的提交中。

---

## 8. 安全审计与发布前检查

必须执行并报告：

### 8.1 文件检查

- 所有待上传文件逐项列入白名单；
- 每个文件计算SHA256；
- 检查ZIP是否损坏；
- 检查重复文件；
- 检查空文件；
- 检查路径大小写和跨平台兼容性；
- 检查Markdown相对链接；
- 检查代码引用的本地绝对路径；
- 检查是否误包含原始数据。

### 8.2 秘密信息检查

使用可用的秘密扫描工具检查：
- API key；
- token；
- password；
- private key；
- credential；
- `.env`；
- Git remote中是否包含嵌入凭据。

扫描结果必须记录。发现疑似秘密时先隔离，不得上传。

### 8.3 Git历史检查

在首次发布前检查整个待提交Git历史，不仅检查当前工作树。

确保：
- 没有先提交敏感文件再删除；
- 没有把原始数据写入Git历史；
- 没有将私有本地路径和凭据写入历史；
- `.gitignore`在首次提交前生效。

### 8.4 许可证检查

生成第三方资产登记表：
- 名称；
- 来源URL；
- 作者/组织；
- 许可证；
- 本仓库使用方式；
- 是否允许再分发；
- 核验状态。

未确认的第三方文件不得上传。

### 8.5 仓库发布

确认仓库为Private后才允许推送。

创建后立即核验：
- 远端仓库可访问；
- Visibility为Private；
- Default branch正确；
- 分支正确；
- Commit SHA一致；
- 文件数量和路径正确；
- 远端关键文件SHA256与本地一致；
- 无敏感文件。

---

## 9. 新对话接续机制

创建`NEW_CHAT_START_PROMPT.md`，内容应要求新对话：

1. 通过已连接GitHub读取本仓库；
2. 首先读取`RESEARCH_CONTINUATION_START_HERE.md`；
3. 按入口指定顺序读取状态、决策登记、Codex工作状态及当前任务书；
4. 核对实际HEAD、分支和Commit；
5. 不把旧交接文件中的历史状态误当成当前状态；
6. 先输出独立审阅结论，再给下一步建议；
7. 不擅自访问Test或启动真实拟合；
8. 不重复已完成的v3实现；
9. 每次形成新决定时更新决策登记；
10. 每次Codex交付后更新工作状态。

必须说明：GitHub连接器只提供经授权的仓库访问；新对话必须实际读取文件，不能假定自动拥有仓库内容。

---

## 10. 首次发布的具体执行顺序

按顺序完成，不要跳步：

### Step 1：资产盘点

- 找到本地科研完整接续包；
- 找到v2 ZIP；
- 找到v3 ZIP；
- 找到B2正式结果包；
- 找到Cold-Day候选CSV；
- 找到当前任务书和决策登记；
- 找到源码、测试和必要证据。
- 输出`ASSET_INVENTORY.csv`。

缺失文件必须登记，不能虚构。

### Step 2：建立本地候选仓库

在独立目录创建新仓库，不得在旧COLDWAVE仓库内部建子仓库。

建立目录、入口文档、管理文件、`.gitignore`和`.gitattributes`。

### Step 3：资产迁移与去重

- 依据白名单迁移；
- 对比v2/v3同名文件；
- 记录版本来源；
- 生成`IMPLEMENTATION_LINEAGE.md`；
- 保留历史交接但更新当前状态；
- 生成资产索引和SHA256。

### Step 4：全量安全与一致性审计

执行第8节全部检查。

### Step 5：本地预发布验收

至少完成：
- Markdown链接检查；
- 路径检查；
- SHA256核验；
- 目录检查；
- 关键入口文件可读性检查；
- 代码/测试/协议对应关系检查；
- 敏感信息和许可证检查。

### Step 6：创建Private GitHub仓库并发布

用户已授权本次创建和发布审核通过的首批资产。

使用已授权GitHub连接或已登录GitHub CLI完成操作。不得在脚本、日志或Commit中暴露凭据。

### Step 7：远端回读验收

重新读取GitHub远端文件，核对Commit、分支、Visibility、文件路径和关键哈希。

### Step 8：生成交接报告

交付：
- 仓库URL；
- 仓库Visibility；
- 默认分支；
- 活动分支；
- 首次发布Commit SHA；
- Tag（如有）；
- 文件总数；
- 资产白名单；
- 排除文件及原因；
- SHA256清单；
- 安全扫描结果；
- 许可证检查结果；
- 远端回读核验结果；
- 当前Codex B状态；
- 新对话启动Prompt；
- 尚未解决的问题。

---

## 11. 明确禁止事项

本任务不允许：

- 修改旧COLDWAVE仓库；
- 修改G05及其历史资产；
- 修改B2正式结果；
- 修改原始数据；
- 读取Final Test真实数值或标签；
- 启动扩散正式训练；
- 启动正式生成；
- 启动预测拟合；
- 将v3标记为已共同接受或已冻结；
- 上传原始天气/源荷数据；
- 上传Test数据；
- 上传密钥或身份映射；
- 上传未经许可证核验的第三方代码或论文全文；
- 将Public仓库作为替代方案；
- 伪造GitHub发布或远端核验成功；
- 在没有必要时重写v2/v3实现。

---

## 12. 最终交付要求

本地交付目录至少包含：

```text
ECF_GITHUB_REPOSITORY_INITIALIZATION_20261107/
├── TASKBOOK_EXECUTION_REPORT.md
├── ASSET_INVENTORY.csv
├── UPLOAD_ALLOWLIST.csv
├── EXCLUSION_REGISTER.csv
├── LICENSE_REGISTER.csv
├── SECRET_SCAN_REPORT.md
├── GIT_HISTORY_AUDIT.md
├── IMPLEMENTATION_LINEAGE.md
├── SHA256_MANIFEST.csv
├── NEW_CHAT_START_PROMPT.md
├── REPOSITORY_PUBLICATION_REPORT.md
└── repository/   # 本地仓库工作副本或其可验证路径
```

注意：目录名中的“PUBLICATION”指发布记录，不代表仓库公开；仓库必须为Private。

最终报告必须明确区分：

- `LOCAL_REPOSITORY_READY`
- `ASSET_AUDIT_PASS`
- `SECRET_SCAN_PASS`
- `LICENSE_REVIEW_PASS`
- `LOCAL_VALIDATION_PASS`
- `PRIVATE_REMOTE_CREATED`
- `INITIAL_COMMIT_PUSHED`
- `REMOTE_READBACK_PASS`

只有所有适用项目真实通过，才能宣称首批发布完成。

完成后停止，不启动科研训练。等待研究者使用新仓库建立新对话，继续v3独立审阅与后续实验决策。
