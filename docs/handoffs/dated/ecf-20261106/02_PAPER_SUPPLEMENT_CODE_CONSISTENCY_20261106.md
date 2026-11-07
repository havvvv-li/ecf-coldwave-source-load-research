# Lu等（2026）补充材料与官方源码一致性备忘（2026-11-06）

**状态**：供新ChatGPT窗口与Codex B科研核查使用。已基于用户上传的27页Supplementary Information PDF以及公开GitHub某一提交所见代码；**不是作者实际训练运行日志的审计**，不得把源码默认值断言为发表时真实运行配置。

## A. 来源和可复核版本

- 论文：Nan Lu et al., *Electricity load forecasting under extreme heat and cold waves*, Nature Communications (2026), DOI `10.1038/s41467-026-77014-0`。
- 补充PDF：`41467_2026_77014_MOESM1_ESM(1).pdf`，27页（本包含原样副本）。
- 公开仓库：`https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting`。
- 本轮实际核查的代码提交：`0036608424c12597a4dbebf564842593831d0b54`。应标明是**该提交**的代码，而非假定此后所有版本相同。
- 主要代码文件：
  - `forecasting_using_generated_samples/Dataset_Loader_2D.py`
  - `forecasting_using_generated_samples/Forecasting_model_training.py`
  - `forecasting_using_generated_samples/Models_2D.py`
  - `forecasting_using_generated_samples/diff_Model_2D.py`
  - `forecasting_using_generated_samples/diff_training_2D.py`
  - `forecasting_using_generated_samples/generate_new_samples_2D.py`

## B. 论文补充材料已确证的规定

| 补充材料 | 明确内容 | 对本研究意义 |
|---|---|---|
| Supplementary Note 1，PDF第3页，式(1) | 日温度`(Tmax+Tmin)/2` | ECF不直接对5min/15min/小时温度取全日均值 |
| 第3页，式(5)–(7) | 当前三日均温、前30天背景、ECF定义 | 固定公式及日期窗口 |
| 第3页，阈值说明 | 气候长期记录不足，使用`available pre-test training period only`的T05参考 | 排除主方案用测试温度拟合阈值；对Validation是否参与未逐项拆解 |
| 第3页，样本映射 | ECF<0为寒潮日；预测样本以**目标日**判别 | 统一日期索引，而非任意窗口起点 |
| Supplementary Note 3，第5页表1 | 4层U-Net、CNN、VE、1000步、σmin=.01、σmax=50、Batch32、LR1e-4、800epochs、SNR .2、引导强度{5,10}Val选 | 未来复现扩散需对齐或注明任务改造 |
| Supplementary Note 3，第7页式(14) | 二元极端/非极端分类损失写法 | 我们仅寒潮的二分类合法；代码另采用三类 |
| Supplementary Note 3，第8页式(18) | 生成成对`(Xsyn,Ysyn)` | 后续训练不能只有生成气温没有合法源荷标签 |
| Supplementary Note 4，第11页 | 训练数据中随机抽10%验证；预报lookback 168小时、2000 epochs、早停150 | 论文自身协议不是我们72/8/20时序切分，不能混称完全复现 |
| Supplementary Note 5，第13–16页 | Distributional descriptors + temporal/event-window descriptors、WD、MMD、diversity | 可适配到我们日/固定窗口真实性评价，不强求完整事件 |
| 图3，第23页及图5，第25页 | 直接生成增强有时退化；加入表示解耦后不同合成比例效果变化 | 支持先检验真实生成样本，再决定是否引入表示解耦 |

### 论文规范ECF公式（温度日`d`）

\[
T_d = (T_{max,d}+T_{min,d})/2
\]
\[
ECI_{sig,d}=(T_d+T_{d+1}+T_{d+2})/3-T05
\]
\[
ECI_{accl,d}=(T_d+T_{d+1}+T_{d+2})/3-(T_{d-1}+\cdots+T_{d-30})/30
\]
\[
ECF_d=\min(0,-ECI_{sig,d}\min(-1,ECI_{accl,d}))
\]

寒潮日 = `ECF_d < 0`。**在所有窗口有效时，符号由`ECI_sig<0`决定，30日适应项只改变ECF强度而不改变寒潮日二分类；这是从论文公式推导出的数学性质，不是补充材料单独声称的结论。**

## C. 公开代码与论文补充材料不一致的具体证据

| 事项 | 补充材料 | 指定提交的实际代码 | 判断/风险 |
|---|---|---|---|
| T05 | 测试前训练期参考 | `Dataset_Loader_2D.clear_diff_data`先读取2015–2017整体算T05；`Forecasting_model_training.train_dataloader`先算T05再`test_size=0.2`随机划Val | “training”具体是否含Val未充分文字明确；公开代码采用先阈值后Val分割 |
| Test T05 | 训练参考应一致用于样本组织与最终评价 | `test_dataloader`调用`clear_diff_data(...'2017/12/31/00','2018/12/31/23')`，`clear_diff_data`内重新算T05 | 这个测试路径与Supplementary Note 1的统一训练参考阈值不符；注意代码包含2017-12-31一天边界 |
| ECI_sig | `(T_d+T_{d+1}+T_{d+2})/3 - T05` | 扩散`Dataset_Loader_2D.py`: `np.mean(T_i_list[i+7:i+8])-T_05`仅一日 | 显式公式差异，不能照搬为Supplementary Eq.(5) |
| ECI_accl | 当前三日均温减之前30日均温 | 同一扩散模块`i+7:i+10`减`i-23:i+7` | 相对于目标日i+7，适应项与补充公式基本对齐，但Significance不一致 |
| 目标日对齐 | 以预测目标日判ECF | `Forecasting_model_training.py`构造8天，取前7天输入、最后1天目标，但计算ECF用`i:i+3`及`i-30:i` | **疑似**窗口首日/目标日错位；应靠构样和输出配准进一步确认，不宣称作者最终指标必错 |
| 分类器标签 | 补充式(14)二元分类表述 | `Dataset_Loader_2D.py`寒/热/普通分别三维one-hot；`Models_2D.py`CNN输出3维 | 实现方案差异；我们的只寒潮二分类属于明确适配 |
| 扩散学习率 | 表1 `1e-4` | `diff_training_2D.py` `lr=1e-3`, `n_epochs=800` | 初始学习率差10倍 |
| 分类器梯度引导 | 表1从{5,10}验证选择，式(16)(17)使用分类器引导 | `diff_Model_2D.py` `numda=0`且两处使用`score+numda*conditional_gradient` | **该提交默认采样路径分类器梯度系数为0**；不等于断言作者发表实验实际采用0 |
| 分类器参数优化 | 分类器应接受有效梯度更新 | `diff_training_2D.py:classifier_training`里初始化`optimizer=Adam(model.parameters(),lr=lr)`，函数末尾才重新建`Adam(classifier.parameters(),lr=1e-4)` | 潜在更新对象错误，但另有ScoreModel联合CE路径；需查真实调用链，不能断言论文所有分类器未训练 |
| 温度归一化 | 公式按气温与阈值差值有物理意义 | 公开数据加载对选中数据段MinMax归一化后计算日温度和ECF | 二元分类相对阈值可保持，但ECF幅值与物理温度差不可直接对应；主研究建议先用物理气温识别 |
| 扩散输入维度 | 论文展示极端气象与负荷样本 | 公开`generate_new_samples_2D.py`采样形状`(num_samples,2,8,24)`，主要是温度和负荷 | 不是已验证的三目标多气象联合扩散；须另设计和验证 |

## D. 重要理解边界

1. **论文复现目标与代码字节复现不完全相同**：当前新研究**优先按Supplementary Note 1数学定义**实现ECF，公开代码差异形成单独审计。若后续研究算法，也需区分“论文所述方法”与“某代码提交默认路径”。
2. **Train vs Train+Val**：补充材料写`pre-test training period only`，未把计算T05的时点细化到随机抽Val之前/之后；本研究明确分为Train和Dev两个口径，消除歧义。
3. **ECF中的前30日与后2日是数学公式的一部分**：本研究不按完整事件分组，不意味着能删掉30日/3日的ECF窗口。
4. **不能把官方代码默认`numda=0`当成证明论文无分类器引导的事实**：需核查作者真实版本/启动脚本/重训练实验；本文档只指出当前已检查代码路径的差异。
5. **当前阶段只做ECF识别和数据审计**：扩散、分类器梯度及真实性对照属于后续独立科学实验阶段，不要让Codex B突然开始训练。
6. **生成样本评价可采用固定日/窗口特征**：借鉴补充材料的Ramp、温度-负荷相关、峰值时间等，不强制建立完整寒潮事件体系。

## E. 建议作为Codex B补充审阅任务（不影响其正在做B1）

- 在本轮数据溯源交付包中加入`ECF_SUPPLEMENTARY_SOURCE_CODE_CONSISTENCY_AUDIT.md`，记录论文页码/公式、GitHub固定commit/函数/代码行、实际差异、适用范围和当前协议的可执行判断。
- 在ECF单元测试中构造**一个已知温度序列、完整30天前史+3天当前温度**，手算T05-Train/Dev/All与ECF，验证日索引、首尾边界、闰日和缺测；对目标日与窗口首日的错位构造失败测试。
- 未来扩散阶段必须验证引导系数非零、真实梯度可达、比较同种子有/无引导生成差异；**本轮仅登记为未来门槛**。

此文件属于“新取得的补充材料和源码证据”，可纠正此前v0.2中的“补充材料待取得”的旧表述，但**不擅自改变研究者已确认的日级ECF、三数据集、分区比例和两阶段优先级**。
