# A3→B5 V3.1 只读兼容性审计任务书 V1.0

Task ID: A3-B5-V31-READONLY-COMPATIBILITY-AUDIT-20261203
状态：AUDIT_AUTHORIZED / FORMAL_TRAINING_NOT_AUTHORIZED / FINAL_TEST_SEALED
研究者于 2026-12-03 批准一次性完成本审计。原则：保留支撑当前结论所需的科研分析，不做无关全仓审计、重复实验、工程重构或形式性验收。

## 1. 唯一目标及边界

判断原 A3 连续 T/C/R 严重度损失加权是否可公平迁移到原始 V3.1 B5（J-CARRY-W1），形成后续双 Seed 最小实验的决策依据。只读历史源码、配置、合法训练天气及既有结果；允许编写独立轻量统计脚本、生成新审计表和提交科研记录。不执行模型 Forward、Fit、Generation，不更新参数，不改生产代码、划分、原始数据、既有 Checkpoint 或实验结果。不得访问旧 ECF Final Test（12 月全月）作为旧协议的测试数据；在独立且既有授权的 V3.1 协议内仅使用其合法 Train 数据（包含旧协议中已重新分区的日期），V3.1 Final Test 12-20 至 12-31 绝对封存，不读取数值、标签或用作任何统计。Val 仅允许核对已归档的协议、索引、指标与检查点规则，不重新评价或用于权重校准。不得混用后续 339-window QPUR/V2.3 资产。

## 2. 输入与归档位置

- A3 来源 ECF 私有仓库 havvvv-li/ecf-coldwave-source-load-research，分支 research/chifeng-esdf-active，审阅依据 1d410306b3694dd5db692b9e0a4572220904e52c；先同步实际 HEAD。读 historical/ECF_P0_INDEPENDENT_SCIENTIFIC_REVIEW_20261203.md、historical/ECF_CHATGPT_REVIEW_20261203_P0_CONTEXT_AND_A3_B5_BRIDGE.md。
- 原始 A3 实现 source_asset_id S00008：historical/assets/68/68be3685ea210d982504c74cd418f55068303f9910f8ba118a99a5e23a2dafa1.py；校准 S00005；原冻结权重 S00160；按 SOURCE_ASSET_MANIFEST.csv 定位。
- B5 来源 havvvv-li/PRDFA-CfN-Cold-Source-Load-Forecasting，main；任务制定时读取 HEAD 1093d9f8568b8e529193e82f2b3c6e095bc60c0a。不是要求回滚：执行前同步实际 HEAD、定位冻结 V3.1 运行身份。入口 10_experiments/v3.1/FIRST_BATCH_EVIDENCE.md；原批次 10_experiments/v3.1/oc_revision/v3_1_cold_focused/runs/3d9fdf1d005f78d45ac847c24735af6f8bb56b7c789d10b76e11e528d79b6998/ 下 B5_s42、B5_s3407；证据 11_reviews/v3.1/FIRST_BATCH_EVIDENCE_CLOSEOUT_V1.0/。
- 仅查直接有关的冻结协议、训练入口、Manifest、合法 Train 天气、Scaler/配置及运行回执；若远端仅有索引，从已授权本机源文件读取，不导出原始天气/功率、不访问封存数据。确认输入版本与哈希；不要求重新下载所有历史资产或逐文件审计整个仓库。
- 主交付在 PRDFA 仓库 main 的 11_reviews/v3.1/A3_B5_COMPATIBILITY_AUDIT_20261203/，不得干扰并行 QPUR 等任务。ECF 活动分支 historical/ 下追加简短结果索引，引用 PRDFA 固定 commit；不重复复制资产，不改 P0 原归档和其 SHA 清单。按各仓现行发布政策只提交允许的衍生表和文档。若不能双仓提交，明确主交付 commit 和索引未同步原因。

## 3. C1：版本、合法 Train 与 T/C/R 覆盖

确认 B4=STATIC-W1、B5=CARRY-W1、B6=CARRY-W3、B7=CARRY-W5；W 为 Cold 标签损失倍率而非时间窗口。锁定两个 B5 Seed 的原始运行、模型/训练配置、合法目标日列表、数据/Scaler/Checkpoint 身份。预期 342 个唯一合法 Train 目标和 12 个 Cold-Train 阳性日；不是 342 个原始天气日，也不以日历推测合法日期。若不符，查明版本差别，不能改成 339 或自删/补样本。保留原 V3.1 Context/Purge 12-11–12、Cold-Val 12-13–17、Val-Aux 12-18–19、Final Test 12-20–31 的边界。

以冻结 Train 原始小时温度（摄氏物理量，非标准化温度）为依据，核对连续时间、时区/时标、小时聚合口径、缺失/重复、首末日期以及每个目标日 24h、6h 差分前史、72h 尾随累积窗口。原 A3 在连续小时轴计算 C 和 R，不在目标日或批次重置；R 含当前小时，原始序列起点支持不足时使用真实可用短前缀，C 原始轴前六小时为零。逐日记录最小/最大有效滚动长度、短前缀是否与原实现一致、缺失原因；真实数据边界短前缀不等于内部缺测，禁止填补/跨缺口/把裁剪出的训练首窗误作原始时间轴起点。优先忠实复现原边界语义；若需要不同处理（强制完整 72h、改变支持范围等），列为阻塞或待决策，不自行修改或删日。确认目标日天气在 Oracle-weather 协议下合法作为 Train 监督描述，不把权重或目标真实功率新增至 Forward 输入。仅当 342 日期可按原规则合法构造时才给出完整候选权重；部分覆盖单列，不伪称完成。

## 4. C2：忠实重算 A3 校准（不是新权重搜索）

按 S00008 的真实公式实现独立 Train-only 计算：
- 阈值 theta = 冻结 Train 合法原始小时轴温度 P10（包含原协议允许的 Train 历史支持；不是只拼接 342 个目标日、不是全年的 P10）。报告实际用于阈值的小时范围/数量；若原始规则在 V3.1 的适配存在歧义，明确待决策。
- T_d=-min_{h∈d} temp_h；C_d=max_{h∈d} max(0,temp_{h-6}-temp_h)；R_d=mean_{h∈d} sum_{k=0..71} max(0,theta-temp_{h-k})，用合法实际前缀支持，按 24 小时平均。
- 342 个合法 Train 目标上每个分量使用 rankdata(method=average)/N（并列中秩），等权平均得 s_d。不得复制旧阈值、秩映射、lambda、旧权重。
- p=12/342（以核验结果为准），q=0.15+0.85p。A2 参照 w_c=q/p、w_n=(1-q)/(1-p)。仅用于校准，不新增 A2 Fit。相对 ESS=(sum w)^2/(N sum w²)，绝对 ESS=N×相对 ESS。若 342/12 成立，q=0.1798245614，w_c=5.125，w_n=0.85，相对 ESS 目标=0.6177606178。
- w3=exp(lambda*(s-max(s)))/mean(exp(lambda*(s-max(s)))；lambda≥0，沿用原二分/ESS 匹配策略、权重均值1、上限6。若 ESS 匹配导致最大权重>6，按原实现降低 lambda 至最大权重≤6，cap 优先，报告实际 ESS 和偏差；不逐点硬裁剪再随意归一化，不自行调参。不可达或退化说明原因。
- 输出 date、Cold、T/C/R 原值、各分量百分位、s、A2/A3 权重、支持长度、high_non_cold（原定义：非 Cold 且 s≥Train 全部合法日 s 的P90）、资格与原因。最小核验日期一一对应、数值有限、权重正且均值1、cap、ESS、单调性、并列秩及滚动边界几个代表点。无需运行旧 A3 全套程序或新增模型测试。

## 5. C3：必要监督覆盖分析

对 W1、W3、W5（依据原训练代码的二元倍率和均值归一）、A2 参照、A3 候选使用同一342日期，静态计算相对/绝对 ESS、Cold 份额、high_non_cold 份额、其他份额及平均/最大权重；区分旧 A3 的历史值和 V3.1 新值，禁止跨划分性能排名。报告 A3 权重分位数、前1/10/20日期累计份额、最高权重日期及 Cold 标签；每月日期份额、权重份额和两者比值，按季节（月份足够，不额外定义事件阶段）判断集中度。检查 Cold 标签与连续严重度的重叠、三分量贡献/相关及高权重非 Cold 日期究竟体现低温、降温还是暴露（表即可），解释是否有单一分量或季节主导。若已有合法同日期的 B5 Train 误差可直接匹配，可作为辅助；不是验收前置，不新增 Forward，不强配 Train 权重与 Val 误差。若原采样顺序/日期次数已归档或能不调用模型地确定性复原，计算 W1/A3 候选的计划加权曝光；若无则注明静态份额不是实际梯度/训练曝光，不补造日志。仅一张组合图（权重/月份）在有帮助时制作；不要求固定图数。

## 6. C4：公平性与最小后续对照设计（只读）

检查原 B5 训练源码和原始两 Seed 配方，列出日期索引、状态初始化/重置和 CARRY 顺序、采样策略及随机流、数据和 Scaler、目标归一/掩码、损失 reduction、优化器、学习率及调度、训练预算、验证域与 checkpoint 槽/选取规则、随机种子及初始化身份；给出路径/函数位置、已证实/待确认。候选 B5-A3-TCR 保持 B5 结构和一切非监督权重配置，只把原按日权重替换为对齐目标日期的 w3；不得通过重采样、改变 batch/state carry 顺序、权重进入 forward、引入差分损失或新模块等改变第二个因素。确认原 loss 按样本的有效点/目标归约后如何应用权重，保留原权重归约分母和正则/辅助项规则，不擅自改成每 batch 重新归一；如果代码不支持该方式，指出最小修改位置，不实际改生产代码。可用几行数组算术检查全1等价、非均匀权重按日期正确对齐；不是模型 Forward。原 Val 驱动调度/选择规则照原配方保留，实际 LR 轨迹可以因损失不同而不同；本任务不是 QPUR 的 OOF 教师，不能移植其调度禁令。仅检查规则，不读取新 Val 数值或用 Val 调权重。

拟议后续同 Seed 比较 B5-W1 与 B5-A3-TCR；原 B5 双 Seed 可复用的条件是起始权重身份、随机数据顺序、模型/数据/预算、优化与选择规则均可追溯且一致，否则提出需配对重跑的理由，当前不执行。B6/W3、B7/W5 的历史同协议结果只作参照，不重跑；不声称 A3 迁移后精度已改善。列出后续要比较的 Cold-Val/Val-Aux 原协议指标、三目标 MAE/RMSE、15min差分误差和原联合指标，保持原 checkpoint 规则，不挑最佳 Seed。可建议保留原实用阈值（3%）的出处及适用范围，不在本轮自行设新通过门槛。

## 7. 精简交付与停止

一次性完成 C1–C4，不逐项等待审批。仅交付：
1. REPORT.md（版本、方法、结果、图表/CSV索引、四项判断、缺口、是否具备最小训练对照条件；含简短科研日志/交接、源路径与哈希、Input/Output commit）。
2. TRAIN_TCR_WEIGHTS.csv（覆盖/权重合为一张逐日表，342日预期；失败日期也列）。
3. CALIBRATION.json（阈值/小时范围、p/q、lambda、ESS、cap、必要口径与核验）。
4. WEIGHT_COVERAGE.csv（分组/月度/集中度/各参照，可按 section 分区或必要拆成两表）。
5. FAIRNESS_MATRIX.csv（关键条件、原 B5、候选、证据定位、结论）。
6. 必要统计脚本与可选一张组合图。源路径/SHA、校验和及交接信息可合入报告或小清单，无需重复文档。

通过条件：原342/12身份明确、覆盖与校准合法、权重分布可解释、仅权重变化的公平对照路径可执行。状态用 AUDIT_PASS / AUDIT_CONDITIONAL / AUDIT_BLOCKED，并逐项明确限制；权重存在季节集中本身不是自动失败，也不可因此擅自优化；没有实际预测收益证据。缺项时继续完成独立可行部分，记录阻塞。提交前确认实际 HEAD、不强推、不覆盖并行工作；一次性归档回读核心文件及 commit。Fit=0、Forward=0、Generation=0、Final Test access=0。完成后立即停止，等待 ChatGPT 独立科研审阅和研究者后续训练授权。
