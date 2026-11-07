# ECF科研GitHub仓库初始化、资产迁移与长期治理任务书

**版本：** v1.0\
**日期：** 2026-11-07\
**执行对象：** Codex B（本地工程执行窗口）\
**任务类型：**
新建私有科研仓库、整理并迁移已审核资产、建立长期接续与版本治理体系、完成发布前后核验。\
**目标仓库建议名：** `ecf-coldwave-source-load-research`\
**预期Owner：** `havvvv-li`（依据现有 COLDWAVE 研究仓库
`havvvv-li/coldwave-source-load-dynamics`；必须先核实本地GitHub登录身份，不得擅自换账号）\
**仓库可见性：** Private，严禁Public。\
**当前科研状态：** CHIFENG-ESDF
v3一致性修订已完成，合成验收及真实只读预检通过；正式扩散训练、正式生成、预测拟合均未启动，v3仍为
`READY_FOR_REVIEW`，不是 `FROZEN`。

------------------------------------------------------------------------

## 0. 给执行者的最高优先级说明

本任务的目的不是简单创建一个空仓库或把若干ZIP原样堆上去，而是建立一个**长期唯一、可追溯、可供ChatGPT新对话及Codex
A/B持续读取和协作的科研档案库**。

本轮希望一次完成：

1.  核验GitHub账户和目标仓库名；
2.  建立独立Private仓库；
3.  对已有科研资产进行盘点、分级、脱敏、许可证检查；
4.  将适合长期保存和跨对话读取的文档、代码、测试、协议、审计证据及结果摘要组织进仓库；
5.  保留关键交付包的原始SHA256和来源身份；
6.  建立统一入口、决策登记、最新状态、Codex工作状态和资产清单；
7.  建立分支、Tag、PR、任务与实验记录管理规则；
8.  推送首批资产并做远端回读核验；
9.  验证GitHub连接器/新对话后续可访问的条件；
10. 输出完整发布报告和新对话启动指令。

**本轮明确授权：**
在完成文件安全与版权审核后，创建目标Private仓库并上传/推送审核通过的首批资产。\
**本轮未授权：**
将仓库设为Public；上传原始真实数据、Test数据、私密身份映射、API密钥、凭据、未获许可的第三方源码；启动任何真实训练、生成或预测拟合；修改B2、v2、v3原始交付内容；将v3标记为已共同接受或冻结。

遇到缺少文件、身份不匹配、许可证不明、数据敏感或哈希不一致时，不得猜测或静默跳过。应记录阻塞项；可继续完成不受影响的部分。

------------------------------------------------------------------------

## 1. 研究仓库定位与边界

### 1.1 新仓库定位

新仓库独立承载：

-   ECF三日寒潮日识别及T05口径；
-   辽宁L-A/L-B、赤峰2022、辽阳Y-A/Y-B的数据溯源和审计文档；
-   Lu（2026）分类器引导扩散文献复现与适配；
-   赤峰天气---风电---PV---负荷三目标联合生成；
-   15分钟H=1下游预测；
-   生成质量评价、真实样本重复采样对照和增强预测评价；
-   Codex A/B协作、科研决策、审计证据、版本和交接。

### 1.2 与旧仓库的边界

旧仓库 `havvvv-li/coldwave-source-load-dynamics`
继续承载原COLDWAVE动力学研究及G01--G05等历史资产。

新仓库不得：

-   迁移或覆盖旧仓库历史分支；
-   修改旧G05/Test资产；
-   将旧COLDWAVE结论自动当作ECF项目的实验结果；
-   将新ECF项目的授权追溯应用到旧项目。

可以在新仓库README中提供旧仓库链接，说明两个项目的研究边界，但不复制旧仓库全部内容。

### 1.3 目标仓库身份

建议目标为：

`havvvv-li/ecf-coldwave-source-load-research`

执行前：

1.  运行 `gh auth status`；
2.  核验当前登录账号；
3.  运行 `gh repo view havvvv-li/ecf-coldwave-source-load-research`
    或等效查询；
4.  检查该名称是否已存在、是否属于用户、是否为空、是否是本任务此前创建的仓库。

若当前登录账号不是
`havvvv-li`，不得在其他账号下擅自创建。若仓库已存在且内容明显属于本项目，可先审计后续接；若已存在但内容不明或不属于本项目，停止创建/覆盖并报告。不得删除或覆盖任何已有仓库。

------------------------------------------------------------------------

## 2. 资产盘点：必须先做，不得直接全量复制

先生成 `migration/ASSET_INVENTORY.csv`，逐项记录：

-   asset_id；
-   原始文件名；
-   原始本地路径（只写在本地报告，不进入公开/远端文档中的用户隐私路径）；
-   文件类型；
-   文件大小；
-   SHA256；
-   来源交付包及版本；
-   是否可解压；
-   内容类别；
-   是否含真实观测值/标签/逐日记录；
-   是否含个人信息、身份映射、密钥或凭据；
-   是否含第三方代码；
-   对应LICENSE/版权声明；
-   建议处理：UPLOAD / SANITIZE / MANIFEST_ONLY / LOCAL_ONLY / EXCLUDE；
-   理由；
-   审核人/审核状态。

### 2.1 首批优先盘点的资产

已知正式资产及身份如下。路径应在本机按文件名定位；路径不确定时不得编造。

  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  资产                    已知文件名/目录                                                                       已知身份或用途
  ----------------------- ------------------------------------------------------------------------------------- ------------------------------------------------------------------------
  最新v3交付              `09_CHIFENG_ESDF_V3_RECONCILED_20261107.zip`                                          63文件，250,213字节；SHA256
                                                                                                                `7ce2d3db9cfa5a36a97b7d33e9fd85387c58c8a0f8411d90a4b50279cad18203`

  v3解压目录              `09_CHIFENG_ESDF_V3_RECONCILED_20261107/`                                             当前任务书、决策登记、源码、测试、证据和运行准备

  v2交付                  `07_CHIFENG_ESDF_FINAL_PRETRAIN_V2_20261107.zip`                                      30文件，327,675字节；SHA256
                                                                                                                `50e0ec1ad0cbfdba7046605a43af6e6b4b08dc15585f8b2c42a9aa63959079b3`

  B2正式结果              `ecf_b2_formal_20261106.zip`                                                          65文件，1,109,731字节；SHA256
                                                                                                                `48379ff997df5f5d245d314e3b0f661ad7f9a026e70ca38378feb33cfe5e7b0c`

  寒潮日候选表            `CHIFENG_COLD_DAY_VALIDATION_CANDIDATES_v1.csv`                                       方案B候选日期表；SHA256
                                                                                                                `6a6af5b78749ade411bb4068379498ac6c4bff23294f2d32a316f902bfcb4094`

  完整科研接续包          `CHIFENG_ESDF_RESEARCH_CONTINUATION_20261107.zip`                                     研究背景、决策登记、完整交接和新对话启动材料；按本机实际文件核验SHA256

  Lu论文PDF               `Lu 等 - 2026 - Electricity load forecasting under extreme heat and cold waves.pdf`   论文阅读来源；优先保留DOI/官方URL和研究笔记，不默认上传整篇PDF

  Lu补充材料PDF           `41467_2026_77014_MOESM1_ESM(1).pdf`                                                  补充材料；优先保留官方URL、页码摘录索引及研究笔记

  Wang/Zhang论文          用户本地PDF                                                                           保留文献元数据、官方链接及分析笔记；不默认复制上传全文
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

v3、v2、B2、候选表的已知哈希必须实际复算。任何不一致均需停止该资产迁移并报告，不能更新"预期哈希"掩盖差异。

### 2.2 允许上传的内容

默认允许（仍须扫描）：

-   用户原创研究文档、任务书、决策登记；
-   用户原创Python源码；
-   用户原创单元测试、合成数据测试；
-   协议、数据字段字典、非敏感manifest；
-   审计报告、资源预算、运行说明；
-   不含真实逐行数据的汇总指标和研究结论；
-   交付包的SHA256、文件清单和版本信息；
-   论文书目信息、DOI/官方URL、合法引用范围内的研究笔记；
-   小型、无敏感信息的合成数据与测试夹具。

### 2.3 必须排除或只保留本地索引的内容

默认 `LOCAL_ONLY` 或 `EXCLUDE`：

-   原始辽宁、赤峰、辽阳天气和源荷工作簿；
-   原始15分钟源荷序列、小时气象序列；
-   Test原始数据、Test标签、Test预测结果及任何可能泄漏Test的派生文件；
-   私密身份映射、联系人、账号、个人信息；
-   API Key、GitHub Token、密码、SSH私钥、`.env`、浏览器Cookie；
-   模型权重、checkpoint、优化器状态、完整生成样本大文件；
-   含本机用户名、私人目录、凭据或数据源访问信息的日志；
-   未确认许可证允许再分发的第三方代码；
-   论文PDF全文，除非明确确认许可允许上传和存储。

**Private仓库不等于可以无条件上传数据。**
真实数据和派生逐日数据仍按数据提供方授权及研究数据管理要求处理。

B2
ZIP尤其需要逐文件检查。不得因为它是正式结果包，就默认上传全部逐日数值。优先上传不含逐行观测值的正式报告、统计汇总、代码版本、manifest和哈希；逐日标签/数值明细仅在确认适合存储后再决定。若无法确认，保留本地并在
`manifests/external_assets/`
登记文件名、SHA256和本地恢复说明，不上传内容。

### 2.4 第三方代码与许可证

对v2/v3所有源码执行：

-   检查仓库LICENSE；
-   检查文件头版权声明；
-   区分原创代码、改写代码、直接复制的第三方代码；
-   对照Lu官方GitHub固定Commit
    `0036608424c12597a4dbebf564842593831d0b54`；
-   对照其他第三方仓库和依赖许可证；
-   形成 `docs/literature/THIRD_PARTY_CODE_AND_LICENSE_AUDIT.md`。

未找到许可证或不能确认再分发权限的第三方源文件，不上传其源码；可以上传本项目原创适配层、接口说明、来源URL、Commit
SHA和引用说明。不得把"私有仓库"当作绕过许可证的理由。

------------------------------------------------------------------------

## 3. 仓库目录结构

按以下结构建立。允许根据实际文件适度增补，但不得省略核心入口和治理文件。

``` text
ecf-coldwave-source-load-research/
├── README.md
├── RESEARCH_CONTINUATION_START_HERE.md
├── LATEST_RESEARCH_STATE.md
├── RESEARCH_DECISION_LEDGER.md
├── CODEX_WORK_STATUS.md
├── DECISION_CHANGELOG.md
├── REPOSITORY_GOVERNANCE.md
├── DATA_ACCESS_AND_PRIVACY_POLICY.md
├── CITATION.cff
├── LICENSE
├── .gitignore
├── .gitattributes
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   ├── ISSUE_TEMPLATE/
│   │   ├── research-decision.md
│   │   ├── experiment-run.md
│   │   └── bug-report.md
│   └── workflows/
│       └── synthetic-tests.yml
├── docs/
│   ├── research/
│   │   ├── CHIFENG_ESDF_FULL_RESEARCH_HANDOFF_20261107.md
│   │   ├── HISTORICAL_CORRECTIONS_AND_RISKS.md
│   │   └── RESEARCH_BACKGROUND_AND_SCOPE.md
│   ├── literature/
│   │   ├── LITERATURE_REGISTER.md
│   │   ├── LU_REPRODUCTION_NOTES.md
│   │   └── THIRD_PARTY_CODE_AND_LICENSE_AUDIT.md
│   ├── audits/
│   │   ├── V3_REVIEW_BASELINE.md
│   │   ├── B2_ECF_RESULT_SUMMARY.md
│   │   └── DATA_PROVENANCE_SUMMARY.md
│   └── handoffs/
│       └── 20261107/
│           └── NEW_CHAT_START_PROMPT.md
├── protocols/
│   ├── ecf/
│   ├── diffusion/
│   ├── generation/
│   ├── forecasting/
│   ├── augmentation/
│   └── evaluation/
├── implementation/
│   ├── v2_pretrain_snapshot/
│   └── v3_reconciled_snapshot/
├── tests/
│   ├── unit/
│   ├── synthetic/
│   └── integration/
├── results/
│   ├── summaries/
│   ├── metrics/
│   └── resource_budgets/
├── manifests/
│   ├── ASSET_MANIFEST.csv
│   ├── SHA256_MANIFEST.csv
│   ├── external_assets/
│   │   ├── DATA_ASSET_REGISTER.md
│   │   └── LOCAL_ONLY_ASSETS.csv
│   └── experiments/
├── experiments/
│   ├── ecf_identification/
│   ├── chifeng_esdf/
│   ├── forecast_h1/
│   └── augmentation/
├── templates/
│   ├── DECISION_RECORD_TEMPLATE.md
│   ├── CODEX_TASK_TEMPLATE.md
│   ├── EXPERIMENT_CARD_TEMPLATE.md
│   └── REVIEW_REPORT_TEMPLATE.md
└── archive/
    ├── delivery_packages/
    └── superseded_documents/
```

### 3.1 重要组织原则

-   根目录入口文件是当前唯一入口，不允许多个"最新版本"并列。
-   `implementation/v3_reconciled_snapshot/`
    保存v3解压后的原始目录结构，不随意改名或重排源码。
-   `archive/delivery_packages/`
    可保存已审核的小型原始交付ZIP，以便精确恢复；不得把含真实数据或未授权代码的包放进去。
-   `protocols/`
    存放当前生效的规范副本。必须在README中说明其来源文件和原始SHA256，防止副本与原交付混淆。
-   `archive/superseded_documents/` 保存被替代的文档，必须标记
    `SUPERSEDED` 和替代文件，不得让旧文件看起来仍然有效。
-   大型模型权重和真实数据不进入Git；只在外部资产登记中记录文件名、大小、SHA256、本地/受控存储位置标识和访问条件。不得记录密码或访问令牌。

------------------------------------------------------------------------

## 4. 首批资产迁移策略

### 4.1 v3：完整保留并作为当前审阅基线

将v3 ZIP解压到
`implementation/v3_reconciled_snapshot/`，保持内部文件相对路径和原始内容不变。

同时将当前有效的核心文件复制到根目录或 `protocols/`
的规范位置，建立来源映射：

-   根目录 `RESEARCH_DECISION_LEDGER.md` ← v3决策登记；
-   `protocols/` ← v3当前统一任务书中的相应协议；
-   `docs/audits/` ← v3冲突审计、预检和资源报告；
-   `implementation/v3_reconciled_snapshot/` ← 完整原始v3交付结构。

复制到规范位置时不得修改原始快照；若为入口可读性做编辑，应标记新文件版本并在CHANGELOG说明。

v3当前状态必须写为：

`READY_FOR_REVIEW`

并明确：

-   v3实现、合成验收、真实只读预检已完成；
-   正式训练未启动；
-   正式生成未启动；
-   预测拟合未启动；
-   尚未共同接受或冻结。

### 4.2 v2：保留原始继承证据

将v2 ZIP及其已审核解压内容保存到 `implementation/v2_pretrain_snapshot/`
或 `archive/delivery_packages/`。保留：

-   原始ZIP；
-   原始SHA256；
-   30文件清单；
-   合成验收；
-   U-Net、VE、PC采样、M0/M1和分类器的原始接口说明；
-   v3继承关系说明。

不得重新训练或修改v2快照。

### 4.3 B2：只上传适宜的摘要和非敏感证据

先检查65文件ZIP内部内容。优先整理：

-   正式结果报告的非敏感摘要；
-   六版本Train/Val/Test寒潮日数量；
-   赤峰Train 9个寒潮日、普通Val 0个寒潮日、原Test
    11个寒潮日及方案B候选3/8划分的研究记录；
-   T05及ECF公式版本、代码Commit、结果SHA256；
-   不含真实逐行观测数据的汇总表。

若某个文件含逐日真实天气/源荷数值或不适合远端存储的派生数据，放在本地并写入
`LOCAL_ONLY_ASSETS.csv`。不得上传整个B2 ZIP直到完成逐文件审查。

### 4.4 完整科研接续包

解压并审核
`CHIFENG_ESDF_RESEARCH_CONTINUATION_20261107.zip`。将其有价值的Markdown分别归入
`docs/research/`、根目录入口及 `docs/handoffs/`。

可以将原始ZIP作为小型归档保存，但不得让旧包中的过期状态覆盖当前v3状态。必须在README和接续入口注明：旧包提供历史研究背景，当前状态以最新根目录文件和v3交付为准。

### 4.5 论文及第三方代码

优先上传：

-   文献登记；
-   DOI/官方链接；
-   论文核心方法笔记；
-   Supplementary Information页码索引；
-   论文与官方源码差异；
-   固定Commit；
-   许可证审计。

未经许可，不上传论文全文或第三方完整源码。

------------------------------------------------------------------------

## 5. 根目录四个核心治理文件

### 5.1 `LATEST_RESEARCH_STATE.md`

必须包括：

-   当前研究目标；
-   当前主线；
-   当前阶段；
-   当前有效数据版本；
-   已完成工作；
-   最新v3状态；
-   Codex A/B状态；
-   当前阻塞项；
-   下一步建议；
-   未授权事项；
-   当前最新Commit和更新时间。

### 5.2 `RESEARCH_DECISION_LEDGER.md`

所有决定分为：

-   `FROZEN`：研究者明确确认，后续不得擅自改变；
-   `CANDIDATE`：候选方案，尚未最终冻结；
-   `UNRESOLVED`：需要共同审阅；
-   `SUPERSEDED`：已被后续决定取代。

每条决策必须包含ID、内容、状态、来源、日期、依据、影响范围和替代关系。

### 5.3 `CODEX_WORK_STATUS.md`

必须逐窗口登记：

-   Codex A/B；
-   当前任务ID和任务书版本；
-   工作分支及Commit；
-   开始/完成时间；
-   当前状态；
-   已完成内容；
-   未解决问题；
-   交付文件；
-   是否已由ChatGPT审阅；
-   是否已由研究者确认；
-   下一步授权。

当前Codex B状态必须准确记录：

`V3_RECONCILIATION_COMPLETE / READY_FOR_JOINT_REVIEW / NO_FORMAL_TRAINING_AUTHORIZATION`

### 5.4 `DECISION_CHANGELOG.md`

记录每次决定变化，不能只覆盖旧状态。必须写明：

-   原决定；
-   新决定；
-   改变原因；
-   谁确认；
-   对协议、代码、数据和实验的影响；
-   是否需要重新测试。

------------------------------------------------------------------------

## 6. Git分支、提交、Tag与PR管理

### 6.1 首次初始化

-   默认分支：`main`；
-   首次导入提交说明：`chore: initialize ECF research archive and v3 review baseline`；
-   首次Tag：`handoff-20261107-v3-ready-for-review`；
-   该Tag表示交接快照，不代表科研结果冻结。

### 6.2 长期分支规则

-   `main`：已审阅、已确认的正式档案和协议；
-   `research/chifeng-esdf-active`：当前ESDF研究工作分支；
-   `codex-a/<task-id>`：Codex A的独立工作；
-   `codex-b/<task-id>`：Codex B的独立工作；
-   `review/<topic>`：需要共同审阅的专项版本。

Codex不得擅自force-push、重写历史、删除Tag或覆盖已冻结文件。

### 6.3 PR规则

首次仓库初始化可以建立首个main提交；之后涉及协议、代码和实验结果的更新原则上通过分支和PR。

每个PR必须说明：

-   对应任务ID；
-   变更文件；
-   研究决策ID；
-   是否改变实验身份；
-   测试结果；
-   数据边界影响；
-   SHA256变化；
-   是否需要研究者重新授权。

Codex可以创建分支和PR，但不得自行宣称研究决定已冻结。

### 6.4 Tag规则

只有共同审阅确认的正式协议和实验冻结节点才能使用 `frozen-*` Tag。

当前v3只能使用 `ready-for-review` 类Tag。

------------------------------------------------------------------------

## 7. 自动化与长期维护

建立轻量级GitHub Actions：

-   只运行合成测试和纯CPU单元测试；
-   不下载或读取真实数据；
-   不访问Test；
-   不使用GitHub Secrets启动训练；
-   不执行GPU训练；
-   不运行真实样本生成。

如果现有测试依赖GPU或私有数据，应拆分为纯合成测试入口；不得为CI伪造真实数据结果。

建立：

-   `.gitignore`：排除数据、权重、缓存、日志、环境文件、个人路径；
-   `.gitattributes`：统一文本换行和二进制识别；
-   `CITATION.cff`：项目引用信息；
-   PR模板、研究决策Issue模板、实验Issue模板；
-   `DATA_ACCESS_AND_PRIVACY_POLICY.md`。

------------------------------------------------------------------------

## 8. 首次创建与推送执行流程

### Phase A：环境和账户核验

1.  检查Git版本、GitHub CLI版本。
2.  检查 `gh auth status`。
3.  确认账号为预期Owner `havvvv-li`。
4.  检查目标仓库是否存在。
5.  检查本地工作目录是否包含未提交的其他项目内容。
6.  不在旧COLDWAVE仓库目录中直接初始化新仓库。

### Phase B：本地暂存区

在独立目录建立：

`[本机路径已移除]`

不要直接在 `ECF_DATA_ROOT` 根目录执行 `git init`。

创建目录结构、迁移审核通过的资产，生成全部manifest。

### Phase C：安全与内容审计

至少执行：

-   ZIP完整性检查；
-   文件SHA256复算；
-   文件类型和体积统计；
-   敏感字符串扫描；
-   `.env`、token、private key、密码扫描；
-   原始数据和Test内容扫描；
-   第三方代码许可证审查；
-   绝对路径和用户名清理；
-   重复文件检测；
-   Git大文件检查。

任何疑似密钥必须排除，并提醒研究者检查是否需要轮换。不得将密钥写入审计报告。

### Phase D：建立Private仓库

确认目标名可用后创建：

`havvvv-li/ecf-coldwave-source-load-research`

必须Private。

启用Issues；不需要启用Public Pages；不创建Public
Release；不允许匿名访问。

若创建命令失败，保留本地暂存区和完整报告，不得退回创建Public仓库。

### Phase E：首批上传

按目录结构上传所有审核通过的文档、源码、测试、协议、摘要和manifest。

优先使用Git提交，不要通过大量单文件API提交制造无意义提交历史。

提交前执行 `git status`、`git diff --check`、敏感文件扫描和哈希核验。

### Phase F：远端验证

推送后：

1.  查询远端默认分支；
2.  查询HEAD Commit；
3.  查询首个Tag；
4.  从GitHub重新clone到独立临时目录；
5.  检查关键文件存在；
6.  对所有上传文件重新计算SHA256；
7.  对比本地manifest；
8.  验证私有可见性；
9.  验证README入口和链接有效；
10. 验证GitHub连接器账号是否能看到该新仓库；若连接器尚未授权，记录需要研究者在连接设置中选择该仓库。

### Phase G：工作分支

从main建立并推送：

`research/chifeng-esdf-active`

该分支供后续研究和Codex任务使用。

不要把v3状态改成FROZEN。

------------------------------------------------------------------------

## 9. 新对话接续入口

根目录必须建立
`RESEARCH_CONTINUATION_START_HERE.md`，其内容应足够短，但必须指向完整资料。

建议阅读顺序：

1.  `README.md`
2.  `LATEST_RESEARCH_STATE.md`
3.  `RESEARCH_DECISION_LEDGER.md`
4.  `CODEX_WORK_STATUS.md`
5.  `DECISION_CHANGELOG.md`
6.  `protocols/`中当前有效协议
7.  `implementation/v3_reconciled_snapshot/`中的实际代码、测试和证据
8.  `docs/research/CHIFENG_ESDF_FULL_RESEARCH_HANDOFF_20261107.md`
9.  需要时查阅v2、B2及历史纠错。

新对话必须首先核对仓库HEAD、分支、Tag和入口文件更新时间，不得仅凭旧聊天记忆推断状态。

仓库中必须保存
`docs/handoffs/20261107/NEW_CHAT_START_PROMPT.md`，提供可复制的新对话启动指令。

------------------------------------------------------------------------

## 10. 最终交付

Codex B必须交付：

1.  新仓库URL；
2.  Owner和Private可见性核验结果；
3.  默认分支及HEAD Commit SHA；
4.  工作分支及HEAD SHA；
5.  Tag名称及Commit SHA；
6.  目录树；
7.  上传文件总数、总字节数；
8.  上传/脱敏/仅manifest/本地保留/排除资产统计；
9.  `ASSET_INVENTORY.csv`；
10. `SHA256_MANIFEST.csv`；
11. `THIRD_PARTY_CODE_AND_LICENSE_AUDIT.md`；
12. `DATA_ACCESS_AND_PRIVACY_POLICY.md`；
13. `RESEARCH_CONTINUATION_START_HERE.md`；
14. 更新后的四个根目录治理文件；
15. GitHub Actions合成测试结果；
16. 独立clone回读验证结果；
17. 连接器可见性状态；
18. 尚未解决的阻塞项；
19. 本地恢复包及SHA256；
20. 新对话启动指令。

最终状态应记录为：

`PRIVATE_REPO_CREATED / INITIAL_ASSETS_PUSHED / REMOTE_CLONE_VERIFIED / SHA256_VERIFIED / CONTINUATION_ENTRY_READY`

若连接器权限仍需用户手动授权，单独标记：

`CHATGPT_CONNECTOR_ACCESS_PENDING_USER_ACTION`

------------------------------------------------------------------------

## 11. 本轮禁止事项

-   不把仓库设为Public；
-   不上传原始天气/源荷数据或Test数据；
-   不上传密钥、密码、私钥；
-   不上传无许可证的第三方完整源码；
-   不上传未经审核的B2全量ZIP；
-   不修改v2/v3原始交付快照；
-   不修改B2正式结果；
-   不修改旧COLDWAVE/G05；
-   不启动真实扩散训练、生成或预测拟合；
-   不读取Final Test数值或标签；
-   不将v3标记为共同接受或冻结；
-   不覆盖已有仓库；
-   不删除或重写Git历史；
-   不因为某项资产缺失而伪造替代文件或SHA256。

**完成仓库初始化和首批资产发布后停止，等待研究者与ChatGPT在新对话中审阅v3。**
