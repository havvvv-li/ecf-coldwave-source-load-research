# Codex任务书：ECF历史实验完整科研审阅资产归档与GitHub发布 V2.0

**Task ID：** `ECF-HISTORICAL-REVIEW-ASSET-COMPLETE-ARCHIVE-V2-20261203`

**任务性质：** 历史资产整理、科研审阅数据包构建、必要文件发布、SHA256核验、GitHub一次性归档。

## 一、正式授权与仓库范围

用户明确授权：

本轮允许将与ECF历史实验科研分析、独立审阅、结果复算和图件重绘有关的原始实验资产提交到用户自己的私人GitHub仓库。

授权范围包括：

- 原始实验数据及预测数据；
- 逐点预测和真实值；
- Checkpoint；
- 源代码；
- 训练配置及训练日志；
- 生成轨迹及生成质量诊断；
- 下游预测增强实验；
- 评价脚本、绘图脚本及相关科研文档。

不再将发布范围限制为六份Markdown文档。

但用户的授权不是无筛选上传整个硬盘或整个本地工程。必须按照科研复核必要性进行筛选、去重和组织。

**唯一正式仓库：**

`havvvv-li/ecf-coldwave-source-load-research`

仓库地址：

https://github.com/havvvv-li/ecf-coldwave-source-load-research

默认分支：`main`

本轮目标分支：`research/chifeng-esdf-active`

禁止创建新仓库。

## 二、先核实当前本地与远端状态

此前已知：

- 本地恢复提交：`042587a521a8b9f1b6ee1a337b982bba27dcf339`
- 曾核验的远端活动分支HEAD：`b184eee86c7b21fe08b56f0a1fa6dd48a95f42d5`
- 本地活动工程曾报告HEAD：`a5bc078`

以上仅作为历史参考，开工必须重新读取实际状态。

执行：

1. 检查本地Git工作区、当前分支和未提交修改。
2. 检查恢复提交042587a的父提交及包含文件。
3. 获取GitHub最新远端分支。
4. 检查本地与远端提交关系。
5. 保留现有ESDF活动代码、历史协议和其他窗口提交。
6. 在当前活动分支上完成必要合并。

不得重置、强推或覆盖其他窗口的有效工作。

## 三、发布前资产完整性核对

使用：

`runs/ECF_HISTORICAL_ASSET_RECOVERY_20261203/`

以及：

`historical/`

中的历史恢复材料。

重点读取：

- `ECF_HISTORICAL_ASSET_INVENTORY.csv`
- `ECF_HISTORICAL_RESULT_REVIEW.md`
- `ECF_MIDTERM_PRESENTATION_CANDIDATES.md`
- `ECF_HISTORICAL_SHA256_MANIFEST.csv`
- `RELEASE_ALLOWLIST.csv`
- 原始历史恢复脚本及验证记录。

注意：当前上传给ChatGPT的压缩包只是分析摘要包，不等于完整原始实验资产。

必须按照本地资产清单中的真实路径，找到对应原文件。

不要仅凭清单就认定原始文件已经发布。

## 四、第一优先级：A3/O4/H2/H3完整实验资产

四项实验均需保留两个Seed及两个验证域。

### A3：连续低温严重度监督

必须归档：

- A0与A3原始预测和真实值。
- Seed 42、3407的完整结果。
- Cold-Val、Ordinary Val。
- Wind、PV、Load三目标逐点结果。
- 逐日预测和指标。
- 训练Checkpoint及运行身份。
- 完整配置和样本权重生成规则。
- 相关模型源码、评价脚本和训练记录。

### O4：多尺度过程保护适配

必须归档：

- O4及对应冻结A3基线的预测与真值。
- 两个Seed、两个验证域。
- P4多尺度过程结构源码。
- O4适配器及其Checkpoint。
- 冻结主干和预测头的身份信息。
- O4训练配置、评价脚本和训练记录。

### H2：共享—专属弱去相关

必须归档：

- O4冻结底座身份。
- 共享残差与三条目标专属残差相关源码。
- 弱去相关损失及方差护栏配置。
- 两个Seed的最终Checkpoint。
- 三目标逐点预测与真值。
- 两域指标、Ramp指标和逐日评价。
- H1/H2/O4等必要对照资产。

### H3-Dynamic / H3-Static

必须归档：

- 六路有界门控源码。
- 逐小时P4过程表示及目标专属调制实现。
- H3-Dynamic与H3-Static配置。
- 两个Seed的Checkpoint。
- 三目标逐点预测、真值、Ramp指标。
- 与H2及O4的配对对照。

特别注意：

H3当前实现是逐小时动态门控，不应误写为具有额外可学习递推状态的模型。

## 五、第二优先级：扩散生成完整资产

### 5.1 WCSL正式36条生成轨迹

恢复正式来源：

`M0-W8 / Seed 3407`

必须包括：

- 36条原始生成轨迹的完整数值。
- 9个气象背景与4个Draw的对应关系。
- 每条轨迹的身份、背景和Seed。
- 原始生成版本。
- Phys处理版本。
- 物理掩码及昼夜信息。
- 生成模型Checkpoint。
- 生成配置、采样参数及原始代码。
- 36条轨迹的质量评价结果。
- 生成与真实轨迹对比脚本。

必须能重新计算：

- Wind跨日跳变；
- PV夜间非零和掩码外负值；
- Load均值、标准差及Ramp P95；
- 生成分布和时序特征。

### 5.2 2026-11-22诊断包

恢复原始：

`GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122.zip`

保留原始ZIP作为不可修改的历史来源资产。

同时整理出其中与本次分析有关的：

- 原始数据；
- 质量诊断结果；
- 图件；
- 代码；
- 评价记录；
- 资产SHA256。

不要只发布ZIP中的PDF或PNG。

### 5.3 六组下游增强实验

必须恢复六组正式实验的：

- 实验身份和训练配置；
- Synthetic、Repeat、Natural等必要对照；
- 两个Seed的逐点预测与真值；
- Cold-Val及Ordinary Val结果；
- 目标级、联合及逐日指标；
- Checkpoint；
- 训练日志；
- 评价脚本和对应源代码。

重点保证可以独立复核：

Seed 42：生成相对重复寒潮的联合误差 +4.6%。

Seed 3407：生成相对重复寒潮的联合误差 −4.8%。

必须保持相同路径、相同Seed及相同指标口径，不能混用不同增强协议。

### 5.4 MS-CGDM

保留：

- 文献和方法对照；
- 已有实现比较；
- 研究记录；
- 未找到作者正式实现及复现实验的说明。

不得将文献对照冒充正式复现结果。

## 六、第三优先级：构建ChatGPT可直接分析的标准化复核数据包

这是本轮特别重要的交付要求。

不能只上传原始NPZ、Checkpoint或一份资产索引，然后认为ChatGPT就能独立复算。

需要额外生成一个结构清晰、可直接读取的分析包：

建议目录：

`historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/`

至少包含：

### A. 统一逐点预测表

建议：

`POINTWISE_PREDICTIONS.csv`

字段：

- experiment
- method
- seed
- domain
- target
- timestamp
- date
- lead
- y_true
- y_pred_raw
- y_pred_phys
- valid_mask
- source_asset_id

必须覆盖A3/O4/H2/H3和六组下游增强实验的相关合法验证结果。

如果不同实验输出长度不同，保留实际长度，不强行补齐。

### B. 目标级指标

`TARGET_METRICS.csv`

包括：

MAE、RMSE、R²、Ramp MAE、Ramp RMSE、样本数。

### C. 联合指标

`JOINT_METRICS.csv`

保留每个Seed独立指标及双Seed均值，明确归一化分母和计算范围。

### D. 逐日指标

`DAILY_METRICS.csv`

保留日期、Seed、目标、模型及逐日评价。

### E. 生成轨迹

`WCSL_GENERATED_TRAJECTORIES.csv`

建议长表结构：

- generation_id
- weather_background_id
- draw_id
- seed
- timestamp
- wind
- pv
- load
- wind_phys
- pv_phys
- load_phys
- mask
- processing_version

同时保留原始NPZ，不以CSV替代原始数据。

### F. 生成增强实验

`AUGMENTATION_PREDICTIONS.csv`

保留各组实验的真实值、预测值、Seed、目标、日期、模型和增强类型。

### G. 元数据

至少提供：

- DATA_DICTIONARY.md
- EXPERIMENT_PROTOCOLS.md
- CHECKPOINT_AND_CONFIG_INDEX.csv
- SOURCE_ASSET_MANIFEST.csv
- SHA256_MANIFEST.csv
- REPRODUCTION_GUIDE.md

所有标准化数据必须保留原始单位、指标口径和数据身份，不能在导出时改变结果。

原始文件与标准化文件之间必须能够通过source_asset_id和SHA256追溯。

## 七、资产格式和GitHub存储策略

优先采用：

| 资产类型 | 归档形式 |
|---|---|
| 实验配置 | YAML/JSON |
| 逐点结果 | CSV |
| 原始预测数组 | NPZ |
| 指标 | CSV/JSON |
| 生成轨迹 | NPZ + CSV |
| 源代码 | PY |
| 图件 | PNG/SVG/PDF |
| Checkpoint | PT/PTH/CKPT |
| 原始历史诊断包 | ZIP |

对于较大的Checkpoint、NPZ和ZIP：

优先检查现有Git LFS配置和额度。

可以使用Git LFS管理大文件，但必须核实远端对象确实上传成功，不能只提交LFS指针文件。

若Git LFS不适用，先评估文件大小和GitHub存储限制，再选择适合的私有仓库存储方式。

所有文件均应建立SHA256清单。

不允许因为文件较大就默默遗漏核心资产。

也不要重复上传已有相同SHA256的文件。

## 八、数据和历史边界

用户已经授权提交本次分析所需的历史实验原始资产。

但以下边界仍然有效：

1. Final Test继续封存，不访问、不导出、不上传其性能结果。
2. 不混入其他项目的数据。
3. 不上传密钥、访问令牌及私人认证信息。
4. 不修改原始实验文件。
5. 不修改冻结实验协议。
6. 不改变原始预测和真实值。
7. 保留原始文件与Phys处理文件的区别。
8. 保留原始实验时间、Seed、Split和Checkpoint身份。

对于与历史复核无关的大型原始数据文件，只有在确认其为必要依赖时才纳入本次归档；如果已有合法、固定版本的数据资产，应引用其版本和SHA，不重复复制。

## 九、建议归档结构

在现有ECF仓库中建立：

`historical/`

建议：

historical/
- ECF_HISTORICAL_ASSET_RECOVERY_REPORT.md
- ECF_HISTORICAL_RESULT_REVIEW.md
- ECF_MIDTERM_PRESENTATION_CANDIDATES.md
- ECF_HISTORICAL_ASSET_INVENTORY.csv
- ECF_HISTORICAL_SHA256_MANIFEST.csv
- ECF_HISTORICAL_RELEASE_MANIFEST.csv
- review_bundle/
  - ECF_HISTORICAL_REVIEW_BUNDLE_V1/
- experiments/
  - A3/
  - O4/
  - H2/
  - H3/
- diffusion/
  - WCSL_M0_W8_SEED3407/
  - GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122/
- augmentation/
  - H96_WEATHER_HISTORY_V2/

以上是建议结构，应先检查已有目录，避免重复创建或移动原始资产。

## 十、最终完整性验收

发布前逐项检查：

1. A3/O4/H2/H3两个Seed、两个域的逐点数据是否齐全。
2. 所有指标能否从原始逐点结果重新计算。
3. 生成36条轨迹是否完整。
4. 原始与Phys版本是否对应。
5. 六组增强实验的预测与真值是否齐全。
6. Checkpoint是否与RUN_IDENTITY及配置绑定。
7. 评价代码能否读取标准化数据并复算历史结果。
8. 每个文件是否具有SHA256。
9. Git LFS对象是否真实上传。
10. 当前对话可用的GitHub读取工具能否访问关键CSV、JSON、MD和必要的分析数据。

如果某个原始资产确实缺失，必须标记缺失，不要通过重新训练或重新生成来弥补。

## 十一、一次性GitHub发布

所有资产整理、标准化、SHA核验及复算完成后，再统一提交。

优先将本轮相关文档、分析数据和必要原始资产放入一个完整归档提交。

如果大文件存储技术限制迫使分开上传，仍应保持一个统一的发布版本和完整Manifest，不允许留下未登记的孤立文件。

提交前再次读取远端HEAD并合并有效更新。

提交后：

- 回读远端目录；
- 核对文件数量和字节数；
- 核对SHA256；
- 检查LFS对象；
- 检查分析包中的CSV/JSON能否实际读取；
- 核对远端Commit SHA。

不得只凭本地Git commit成功就声称远端发布完成。

## 十二、明确禁止事项

本轮只做资产整理和归档：

- 不重新Fit；
- 不重新Forward；
- 不重新生成扩散样本；
- 不更新模型参数；
- 不访问Final Test；
- 不开展参数优化；
- 不修改ESDF当前活动模型；
- 不创建新仓库；
- 不无目的重构代码；
- 不重复执行已经完成的历史实验。

## 十三、最终交付

必须提交一份：

`ECF_COMPLETE_RESEARCH_ARCHIVE_CLOSEOUT_20261203.md`

明确回答：

1. 六份历史文档是否全部纳入发布。
2. A3/O4/H2/H3原始预测、真值、配置、Checkpoint是否全部发布。
3. 36条扩散轨迹是否全部发布。
4. 六组增强实验的原始预测和真值是否全部发布。
5. 2026-11-22诊断包是否归档。
6. 标准化复核包是否可以独立读取和复算。
7. 哪些资产因缺失或存储限制未能发布。
8. 本地文件数、远端文件数、文件大小和SHA256核验情况。
9. Git LFS核验情况。
10. Input HEAD、Output Commit SHA及远端分支。
11. 是否发生任何新Fit、Forward、生成或Final Test访问，必须为0。

最终状态：

`ECF_COMPLETE_REVIEW_ARCHIVE_PUBLISHED / INDEPENDENT_SCIENTIFIC_REVIEW_READY`

本轮结束后停止，等待ChatGPT独立科研审阅。

**本任务已经得到用户对相关历史科研分析资产发布的明确授权，无需再将核心预测数据和Checkpoint限制为仅本地保存。**