# Codex B任务书：ECF v0.2三数据集溯源、数据目录整理与ECF计算准备

-   日期：2026-11-06
-   对应协议：`ECF_DAILY_COLDWAVE_PROTOCOL_v0.2.md`
-   任务类型：数据溯源、只读审计、候选数据集确认、ECF实现核对和计算准备。
-   本任务不授权扩散训练、分类器训练或U1/U2/U3预测训练。

## 0. 必须先读

1.  完整阅读配套v0.2协议；
2.  阅读长期科研执行制度；
3.  阅读旧COLDWAVE辽宁数据来源、ERA5处理、对齐、R1/R2/R3归档和权限文档；
4.  阅读ECF论文正文、Supplementary Note 1和官方GitHub源码；
5.  本任务是独立ECF研究，不要重新引入完整寒潮事件、父事件和事件阶段主评价。

若旧文档与本协议的研究范围冲突，以本次新研究决定为准，但不得修改旧实验历史档案。

## 1. 仓库和本地路径搜索

科研仓库： `https://github.com/havvvv-li/coldwave-source-load-dynamics`

研究分支： `research/three-unit-thesis-framework-20261031`

旧三轮归档PR：
`https://github.com/havvvv-li/coldwave-source-load-dynamics/pull/3`

本地搜索线索： `[本机路径已移除]`

辽宁历史搜索锚点（仅供定位，不是已确认最终输入）： -
`outputs/07_response_layer/13_development_response_release/liaoning_2024_guarded_development_training.csv.gz` -
`outputs/07_response_layer/sg0e_era5_plus1_v3/era5_response_aligned_plus1.csv` -
`era5_liaoning_area_weights_25x33.csv` -
`phase2a_r1_boundary_overlay_audit.json`

继续向上追溯原始省级源荷文件、原始气象文件、2024
ERA5月度NetCDF、下载脚本、空间权重、对齐脚本、字段映射、Manifest和SHA256。上述路径可能是派生/受限版本，不能代替原始资产。

赤峰、辽阳请搜索本地数据目录、历史handoff、融合脚本、压缩包和已有结果。不能仅凭文件名判断文件内容。

## 2. G05边界

研究者已明确本次ECF是独立新研究，不应自动继承旧COLDWAVE实验的G05封存限制。

因此： -
本次新研究允许核对、读取和使用完整辽宁2024数据（包括旧G05时间段），按本协议重新划分72/8/20； -
旧COLDWAVE实验的G05历史状态、旧Manifest和旧Test边界不修改； -
本次新研究中落入Test的记录只能用于最终评价和事后ECF寒潮日掩码，不能用于模型训练、生成器拟合或模型选择； -
不得将新研究许可写成旧实验已经解锁G05。

## 3. 辽宁L-A/L-B分别追溯

### L-A：原始集成数据候选

找到原始辽宁2024文件，确认是否同时包含气象与源荷字段。核实气象来源、空间代表性、字段单位、时间戳语义、时区、缺失、重复、异常和时间偏移。

### L-B：省级源荷＋独立ERA5

找到原始省级源荷、ERA5
NetCDF、辽宁省界/格点掩膜、面积权重、ERA5下载与空间聚合脚本、时间对齐脚本、变量映射、`plus1`版本语义、处理日志、Manifest及SHA256。

历史记录曾提到不同变量可能存在约1小时或约8小时的最佳对齐偏移。必须用原始文件和时间语义重新核验，不得直接沿用历史结论，也不得为了追求相关性而事后选择偏移。区分时间戳区间起止、时区转换、观测滞后和程序错误。

尽量让L-A/L-B使用相同源荷目标、时间覆盖、划分和评价目标。比较气象来源及ECF日标签差异。不得把L-A/L-B气象列混拼。

## 4. 赤峰与辽阳

### 赤峰2022

找到源荷和气象原始文件；验证15分钟气象表是否部分变量每小时重复4次；识别每个变量真实有效分辨率、时间标签、时区和缺失；不得把重复小时值描述为独立15分钟天气观测。

### 辽阳2023---2026

核验历史文件线索： - `source_2023-2026天气.csv` -
`SOURCE_LOAD_METEO_15MIN_FUSED_v1.2.csv.gz`

检查5分钟气象聚合到15分钟的脚本、区间端点、聚合统计量、时区和缺失规则；核验源荷文件真实格式，不按扩展名猜测。

重新统计负荷、风电、PV有效覆盖期；逐年完整度；PV负值数量、幅度、时段和持续长度；辐射变量缺失情况；Y-A共同支持集和Y-B目标专属支持集。A/B均保留，尽量固定相同Validation/Test日历区间。

## 5. 统一数据工作区

检查磁盘容量后，提出并创建独立`ECF_DATA_ROOT`。不得覆盖、移动或删除旧数据。

建议目录：

``` text
ECF_DATA_ROOT/
  00_registry/
  01_raw_immutable/
    LIAONING_2024/L_A_original_integrated/
    LIAONING_2024/L_B_source_load/
    LIAONING_2024/L_B_ERA5_raw/
    CHIFENG_2022/
    LIAOYANG_2023_2026/
  02_interim_aligned/
  03_derived/splits/
  03_derived/daily_temperature/
  03_derived/ecf_t05_train/
  03_derived/ecf_t05_dev/
  03_derived/ecf_t05_all/
  04_audit/
  05_scripts/
  06_reports/
```

原始文件字节不可变。若复制，复制后核对SHA256。每个派生文件记录源文件哈希、脚本哈希、参数和生成时间。大型原件可通过Manifest引用原路径，但必须确保路径稳定和可追溯。

## 6. 缺失、负值和异常只审计，不自动修复

输出缺失位置、比例、连续缺失长度、按月/变量分布；重复时间戳和不规则间隔；单位与量纲；负值数量、幅度、日期和时段；PV夜间/白天负值分布；气象异常。

禁止统一将负值裁剪为0、因PV负值删除整天、全局自动插值、全数据拟合Scaler、直接把IQR裁剪写回原始数据，或未经证据把PV负值认定为错误/净功率。

建立原始值、质量标记、后续候选处理规则三层结构。清洗派生版须经研究者审阅后另行生成。

## 7. 时间切分建议

辽宁与赤峰：72% Train / 8% Validation / 20% Test，时间连续。

辽阳：Y-A/Y-B均保留，具体边界按真实有效覆盖提出；尽量固定相同Validation/Test日历区间；不随机划分窗口。

本轮输出候选边界、时间戳、有效记录数、气象覆盖率和边界风险，不因寒潮数量或模型结果移动Test。

## 8. ECF论文/代码核对

核实日温度统计定义、ECF完整公式、前期30天背景、多日窗口方向和日期索引、T05输入及分位数算法、缺失/闰日/首尾日期处理、论文正文与补充材料和官方代码差异。

对每项给出来源、版本/commit、文件、函数、代码行或论文页码。若Supplementary
Note
1无法取得，明确标记未核实，不得推测。此前"正文training-period、代码可能使用开发期/完整数据段"的判断必须用可定位证据复核。

## 9. ECF计算准备和停止门

本轮允许编写ECF脚本、合成单元测试、只读Preflight和输出清单；不允许正式模型训练、扩散生成或预测。

正式批量ECF计算前，向研究者提交： 1. L-A/L-B文件身份及推荐； 2.
赤峰文件身份； 3. 辽阳Y-A/Y-B支持范围； 4.
精确Train/Validation/Test边界； 5. 日温度定义； 6.
ECF公式和论文/代码差异报告； 7. 三种T05计算范围和边界处理； 8.
预计不可判定日期规则。

共同审阅通过后，才按确认版本正式计算ECF。

## 10. 交付文件

至少交付： 1. `THREE_DATASETS_PROVENANCE_AUDIT.md` 2.
`LIAONING_LA_LB_COMPARISON.md` 3. `LIAONING_SOURCE_AND_ERA5_LINEAGE.csv`
4. `CHIFENG_2022_DATA_AUDIT.md` 5. `LIAOYANG_2023_2026_DATA_AUDIT.md` 6.
`DATASET_FIELD_UNIT_DICTIONARY.csv` 7. `DATASET_TIME_ALIGNMENT_AUDIT.md`
8. `DATASET_COVERAGE_MISSINGNESS.csv` 9. `PV_NEGATIVE_VALUE_AUDIT.csv`
10. `PROPOSED_SPLIT_BOUNDARIES.csv` 11.
`ECF_PAPER_CODE_IMPLEMENTATION_AUDIT.md` 12.
`ECF_PREFLIGHT_AND_TEST_REPORT.md` 13. `SOURCE_FILE_MANIFEST.csv` 14.
`SHA256_MANIFEST.csv` 15. `README.md`

每个结论标记为：本轮实证核验、历史证据、尚未核实、受文件缺失/权限限制无法核实。

## 11. 最终停止条件

交付后停止，不训练、不生成、不预测、不修改旧COLDWAVE实验、不提交推送Git。等待研究者审阅候选数据集和切分边界，再进入正式ECF计算。
