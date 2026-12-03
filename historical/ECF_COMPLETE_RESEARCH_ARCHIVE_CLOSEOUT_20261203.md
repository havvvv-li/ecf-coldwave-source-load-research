# ECF 完整科研审阅资产归档收尾回执

Task ID 为 ECF-HISTORICAL-REVIEW-ASSET-COMPLETE-ARCHIVE-V2-20261203。最终状态为 ECF_COMPLETE_REVIEW_ARCHIVE_PUBLISHED / INDEPENDENT_SCIENTIFIC_REVIEW_READY。

## 发布范围和完成情况

| 项目 | 实际结果 |
| --- | --- |
| V1 六份历史文件 | 已全部纳入远端，保持 042587a 中的原字节。旧发布失败状态属于 V1 历史 |
| A3/A0 | 两 seed、两域、三目标逐点预测与真值、权重规则、代码、配置和最终检查点齐全 |
| O4/A3 | 两 seed、两域、P4 源码、冻结原头与主干身份、最终检查点、日志和评价齐全 |
| H2 | 同 seed O4/H1 对照、弱去相关及方差护栏、最终权重、两域逐点结果和日志齐全 |
| H3-Static/H3-Dynamic | 同形六路有界门控源码、两 seed 的静态及动态权重与逐点结果齐全。Dynamic 为逐小时状态条件门控 |
| WCSL | 正式 M0-W8/Seed3407 的 9 背景×4 draw、原始 NPZ 和 CSV、Phys 标签版本、掩码、条件、生成器 Checkpoint 和代码齐全 |
| 六组增强 | Natural/Repeat/Synthetic 在完整和天气辅助两条路径的双 seed、双域逐点、Checkpoint、配置、训练日志、指标和源码齐全 |
| 2026-11-22 诊断 | 原始 ZIP 不变，CRC 和所有内部清单核验通过；数值、图件及脚本完整归档 |
| 标准化复核包 | 654,336 行逐点，192 行目标级、6,816 行逐日、96 行独立 seed 及均值联合指标，生成长表 3,456 行，16 个完整分表 |
| 权重与代码身份 | 28 份最终检查点与配置/计划绑定通过；112 项冻结源码哈希通过 |
| 原件与去重 | 531 条源文件记录，445 个唯一原件内容；源原件唯一字节数 603,166,717，无损压缩及去重后 247,568,112 字节 |
| 独立复核 | 使用远端新下载副本重算全部目标/逐日/联合指标，并重算生成问题和 F2/F1 配对收益，通过 |
| 原始数值保持 | 654,336 行预测、真值及原时间字段与原表逐值一致 |
| 缺失 | 未找到 MS-CGDM 作者实现及正式复现实验、原始计量单位认证、P1/P2 预测区间及同体系 Persistence。未以新实验填补 |

## 远端和字节核验

仓库为用户指定私有仓库 havvvv-li/ecf-coldwave-source-load-research，目标分支 research/chifeng-esdf-active。main 未改动。所有现有 ESDF 提交关系保留。

- Input remote HEAD 为 b184eee86c7b21fe08b56f0a1fa6dd48a95f42d5。
- Input local HEAD 为 042587a521a8b9f1b6ee1a337b982bba27dcf339，父提交 a5bc078551d3041224495399a7e43be1ff1b66ea。
- Output Commit SHA（完整科研资产提交）为 3fd2ea611b8fe0168c04ec3455b4df546a4d29d6。
- 数据提交的 historical 本地文件数和远端文件数均为 526，总计 445,541,960 字节，526 项 SHA256 均通过。
- 独立取回采用全新本地审计副本，未依赖本地 Git 已有对象。当前 GitHub 读取工具已读回九个关键 CSV/JSON/MD，返回 Git blob SHA 与本地一致，含 Ordinary Val 逐点、生成轨迹及检查点配置索引。
- 本回执与 publication 下的远端验证文件在完成数据提交回读后补记。数据提交中的所有原始资产保持原身份。最新分支提交与文件总数由最终发布回执记录。
- 没有使用 LFS，没有指针占位。最大单文件 75,261,012 字节，小于普通 Git 单文件上限。GitHub 对其超过 50 MB 推荐大小给出了提示，实际文件已成功上传、独立下载并核对。
- 首次推送遇到连接重置，改用既有 Windows 本机代理及 HTTP/1.1 后成功。后续发布保持同一私有仓库与分支，未强推。

## 直接审阅和复算入口

[标准化复核包](review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/README.md) 包含数据字典、独立重算和原件恢复入口。SOURCE_ASSET_MANIFEST 用 source_asset_id 连接原件 SHA256 与 archive_path。encoding=gzip 时解压后的哈希与原始文件一致，identity 为原字节。

[远端原件验证](publication/REMOTE_PAYLOAD_VERIFICATION.json)、[远端指标复算](publication/REMOTE_INDEPENDENT_RECOMPUTATION.json)、[逐值验证](publication/EXACT_SOURCE_VALUE_VERIFICATION.json) 和 [读取工具验证](publication/GITHUB_TOOL_READBACK.json) 可供复查。ECF_HISTORICAL_RELEASE_MANIFEST.csv 覆盖全部数据提交文件，publication/PUBLICATION_SHA256.csv 补录该清单及收尾文件；完整性清单自身通过 Git 提交对象及最终本地回执核验。

本轮 Fit=0、Forward=0、生成=0、Final Test 访问=0。原始实验和冻结协议均保留，所有新文件属于历史归档与只读复算。本轮完成后等待独立科研审阅。
