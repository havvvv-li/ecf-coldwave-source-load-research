# ECF_SUPPLEMENTARY_SOURCE_CODE_CONSISTENCY_AUDIT

日期：2026-11-06。性质：独立文献与源码静态审阅，补充当前数据审计；不替代或修改 ECF v0.2 协议。未执行任何模型、生成、训练或真实数据批量ECF计算。

## 核查身份、范围与证据等级

补充材料：`[本机路径已移除]`，27页，SHA256 `D183F088B81572F14ECC805436FA83B81FC2361CD0DFC5226A25962A448F6056`。本报告页码均为PDF从1开始的页码，与印刷页码一致。已完整提取阅读Note 1、Table 1、Note 3—5相关页。正文PDF：`[本机路径已移除]`，正文第5页Experimental setups已核对。

官方仓库：https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting 。实际本地HEAD：`0036608424c12597a4dbebf564842593831d0b54`（提交时间2026-10-14T22:32:22+02:00）。本地路径：`[本机路径已移除]`。`git diff --quiet HEAD`返回0；以下代码证据来自该固定提交的未改动跟踪文件。并非仅凭远端main名称推断版本。

以下用 E/ 表示 `forecasting_using_generated_samples/`，P/ 表示 `forecasting_using_generated_samples_PJM/`；所有行号均为实际本地文件1-based行号。固定版本链接示例：[E/源码目录](https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting/tree/0036608424c12597a4dbebf564842593831d0b54/forecasting_using_generated_samples)。静态分析能证明默认代码行为，不能证明作者用于论文结果的历史运行配置或权重身份。

本报告更新此前“Supplementary Note 1尚未解析”的状态，并纠正旧报告把 `Forecasting_model_training.py::train_dataloader` 称为扩散装载器的表述：该函数是预测模型的装载器；扩散装载器位于 `Dataset_Loader_2D.py`。

## A. 论文与补充材料明确规定

### A1. Note 1：ECF与目标日（第3页，式1、5—7）

日温度不是全部时刻的算术平均，而是 `T[d]=(Tmax[d]+Tmin[d])/2`。令 `M3[d]=(T[d]+T[d+1]+T[d+2])/3`、`B30[d]=mean(T[d-30:d])`（右端不含d），则：

```
ECI_sig[d]  = M3[d] - T05
ECI_accl[d] = M3[d] - B30[d]
ECF[d]     = min(0, -ECI_sig[d] * min(-1, ECI_accl[d]))
cold[d]    = ECF[d] < 0
```

三日窗口含当天与未来两日；背景为当天之前30日，不含当天。T05为日温度第5百分位数，按各数据集测试前可用训练期近似长期气候参考。正文第5页也称训练期参考。预测样本按其**目标日**所属标签判定，数据构建、扩散条件与样本外评价使用一致标签。

Note 1没有进一步区分pre-test training period是否已经排除随机划出的验证集，不能将其自行升级为作者严格Train-only或本研究T05-Dev的精确定义。缺失日、日完整性阈值、分位数插值算法、闰日与跨切分窗口规则也未明示。

代数说明：在有效有限数值下，`min(-1,ECI_accl)`始终负，因此 `ECF<0` 等价于 `M3<T05`；背景项影响ECF幅度，但在该公式下不进一步改变二分类符号。此为公式推导，不是替换公式或删除背景计算的授权。

### A2. Table 1（第5页）

| 项目 | 补充材料规定 |
|---|---|
| 去噪网络 | 4层U-Net，通道32/64/128/256，Gaussian Fourier时间嵌入256 |
| 分类器 | 2层CNN，通道32/64，Max pooling，隐藏激活Sigmoid |
| 优化 | Adam，初始学习率1e-4，最多800轮，batch 32 |
| 扩散 | VE，1000离散步，漂移0，sigma_min=0.01、sigma_max=50 |
| 采样 | predictor–corrector，1000步，引导强度从5或10按验证集选择 |
| corrector | SNR=0.2，步长 `2*(r*||z||/max(||g||,1e-5))^2` |

### A3. Note 3（第7—8页，式11—18）

去噪网络和分类器均使用随机扩散时间下的加噪样本。去噪目标为加权score matching；分类器式14为极端/非极端二分类BCE，式15更新分类器参数。第8页式16—17给出分类器梯度参与predictor与corrector的过程，式18联合输出气象输入与负荷目标。

补充材料内部也存在需澄清之处：第8页写 `∇C`；第19—20页Note 7式40—42及正文条件反向公式写 `∇log p(c|S)`，两者尺度不同，不能视为字面相同。Note 3式16的离散写法也不能直接等同于源码ReverseDiffusionPredictor的全部漂移、步长与随机项。

### A4. Note 4及Note 3 Table 2（第5—6、11—12页）

预测模型共享：随机留出训练集10%为验证，最多2000轮、early stopping 150轮、回看168小时、batch128、Adam、初始学习率1e-3；同一输入及切分。简单模型在预设候选空间按最低验证损失选择，复杂Transformer采用官方默认/推荐设置以控制调参预算。

Table 3：MLP隐藏宽度64/96/128；LSTM和FC宽度64/128；CNN两卷积层候选32/64、FC64/128；另列N-BEATS和ImpactNet候选。Note 3要求先选择普通backbone，再固定该配置，仅调ESDF专属超参数，避免额外backbone重调优势。正文第5页将最后一年极端期作为最终测试；不能据此改变本研究72/8/20。

### A5. Note 5（第13—16页，Tables 4—5、式30—32）

分布描述符：负荷均值、标准差、最小/最大、q90/q95/q99、累计和；温度均值、标准差、最小/最大、q01/q05/q95/q99；负荷—温度Pearson相关。

时序形态描述符：负荷峰值与峰值时刻、平均/最大绝对相邻变化、超过样本自身q95的步数与累计超额、寒潮温度最小值及其时刻、负荷峰值与温度极值的时间差。

评价分别对照全部真实样本和真实极端样本：逐描述符Wasserstein-1再组内平均；RBF核联合描述符MMD²（式31含对角项的估计）；多样性为描述符向量两两欧氏距离均值。第16页明确距离计算前用真实训练数据统计标准化各维度。分布相似性与下游预测效用应分别评价。

## B. 官方源码实际实现

| 主题 | 文件、函数、行号 | 实际证据 |
|---|---|---|
| 扩散数据期 | E/Dataset_Loader_2D.py `clear_diff_data` L15—38 | 选2015-01-01至2017-12-31；整段归一化后，每24条用max/min构造日温度；L37对该段直接percentile(5) |
| 扩散ECF | 同函数 L46—56；`clear_extreme_data` L131—151 | 目标日d=i+7；sig只取`[i+7:i+8]`一天；accl取`[i+7:i+10]`三天减`[i-23:i+7]`30天 |
| 预测ECF | E/Forecasting_model_training.py `clear_diff_data` L53—104 | L77独立算当前所选段T05；L93—95取`[i:i+3]`及`[i-30:i]`，ECF对应d=i |
| 预测目标 | 同文件 `clear_diff_data` L88—90；`train_dataloader` L115—129 | 联合切片为8天`[24*i:24*(i+8)]`；label取最后24小时，即d=i+7；输入取前7天 |
| 测试T05 | 同文件 `test_dataloader` L230—265，尤其L242 | 重新调用clear_diff_data，日期2017-12-31至2018-12-31，因此T05由此测试选择段重算，并未传入训练阈值 |
| PJM对应路径 | P/Forecasting_model_training.py `clear_diff_data` L108、128、150—152；`test_dataloader` L292—304 | 同样对传入当前段算percentile；测试默认2023-05-01至09-30；测试调用重新计算参考阈值 |
| 类别 | E/Dataset_Loader_2D.py `diff_dataloader` L71—80；Models_2D.py `ClassifierModel` L38—78 | cold/hot/common三类one-hot；输出层L53为3维logits；冷类优先于热类 |
| CNN激活 | E/Models_2D.py `ClassifierModel` L56、63、67、71、73 | 卷积隐藏层用`x*sigmoid(x)`即Swish，FC用ReLU，非纯Sigmoid |
| score网络 | 同文件 `ScoreModel` L82—207 | U-Net四组通道与256 Fourier嵌入；包含内部classifier，forward同时返回score和classification |
| 训练损失 | E/diff_Model_2D.py `sde_loss_fn` L118—132；`classifier_fn` L144—161 | 加噪score损失加三类CrossEntropyLoss；单独classifier_fn也是CrossEntropyLoss |
| 扩散优化 | E/diff_training_2D.py `train` L25—64 | lr=1e-3、Adam、800轮；按训练平均损失保存最佳权重，无该函数内验证集选择 |
| 极端专属训练 | 同文件 `train_extreme` L69—104 | lr=1e-3，600轮；为另一条基线训练路径，不将其600轮混写为主train配置 |
| 分类器专属训练 | 同文件 `classifier_training` L110—143 | 循环前优化器是model.parameters()、lr=1e-3；损失来自传入classifier；循环后才创建classifier.parameters()、lr=1e-4且无后续step |
| 采样引导 | E/diff_Model_2D.py L12，`SDE.reverse/RSDE.sde` L80—100 | numda=0；对cold softmax概率第0类求梯度，再乘numda加到score |
| corrector引导 | 同文件 `LangevinDynamicsCorrector.update_fn` L377—412 | 同样softmax概率梯度；score_norm与更新方向均为score+numda*gradient |
| PJM引导 | P/diff_Model_2D.py L12 | numda=10；不能把欧洲默认0推广到整个仓库 |
| PC入口 | E/generate_new_samples_2D.py `generate_coldwave_samples` L17—47 | VE(N=1000)、2通道8×24样本、加载country权重；ReverseDiffusionPredictor+LangevinDynamicsCorrector(snr=.2,n_steps=1)；末尾clamp[0,1] |
| PC顺序/数值 | E/diff_Model_2D.py `pc_sampling` L319—346；corrector L405—411 | 每步先corrector后predictor；步长分母未见max(norm,1e-5)保护；使用batch平均范数 |
| 预测验证比例 | E/Forecasting_model_training.py `train_dataloader` L132，`coldwave_dataloader` L168，`train_dataloader_conditional` L221 | 实际随机test_size=.2，不是.1；最后一条路径在真实与合成混合后切分，验证集可含合成样本 |
| 预测优化与选点 | 同文件 `training_process` L284—303、360—367；`training_process_dsn` L696—724、839—846 | lr=.001、Adam、2000轮、验证损失选checkpoint、150轮停止；当前代码构造固定模型，并非完整调参实验记录 |

## C. 不一致、影响及证据限定

1. **T05不一致，已确认。** Note 1要求测试前训练参考；E/预测测试入口将测试选择段送回局部percentile。默认训练段覆盖开发数据后再随机分验证，不能称其为严格排除验证的Train-only T05。P/也有同类局部重算路径。原始归一化边界仍由data_scaler默认训练段提供，这不等于复用了训练T05。
2. **预测目标标签错位，已确认。** E/预测clear_diff_data计算ECF[i]，但下游目标是i+7日，ECF标签提前7日。不能仅因两者都采用三日均值就认定目标对齐。P/对应sig也取i:i+3，目标仍取最后24小时。
3. **扩散sig缺两日，已确认。** Dataset_Loader的sig是T[i+7]-T05；accl和30日背景以i+7为中心索引正确，但与Note 1的三日sig不符。该差异可改变二分类结果。
4. **默认引导消失，欧洲路径已确认。** numda=0使有限梯度情况下predictor和corrector的显式分类器梯度贡献为零；仍会计算分类器和反向梯度，不能声称该分支根本未调用分类器。PJM=10提供反例，因此不概括为全仓库引导都失效。未发现当前E/生成入口对numda覆盖为5或10或执行验证选择。
5. **类别与损失不一致。** Note 3给二分类BCE；代码为冷/热/普通三类CE，并在score训练中联合优化分类器分支。两种目标不等价；独立classifier_training还存在优化器对象风险：model与classifier若为不同参数对象，循环不会更新classifier；若共享参数，需看调用身份，不可无条件断言所有分类器从未训练。主train内部classifier可通过联合损失更新。
6. **学习率与激活不一致。** Table 1初始1e-4、Sigmoid；主扩散训练实际1e-3、Swish/ReLU。主train的800轮、batch32及Adam、VE sigma范围/1000步、网络通道/Fourier维度基本一致。分类器循环后1e-4语句不能证明训练循环使用了1e-4。
7. **采样公式差异。** 源码概率梯度与Note 3的∇C接近，但与Note 7/正文∇log p不同；Note 3自身与Note 7也应登记为文献内部差异。源码PC先校正后预测，和第8页说明次序不同；corrector缺分母下限。它们是具体离散实现差异，不据此直接判断论文全部结果无效。
8. **预测验证20%对10%，已确认。** 原始随机切分还可能使相邻8日重叠窗口跨训练/验证，不能直接沿用到本研究连续外推。补充材料本身要求随机10%，并未规定本研究的连续72/8/20。
9. **调参记录不足。** 代码的验证checkpoint与early stopping可见；公开入口中固定模型实例与固定alpha/beta不能证明Table 3完整搜索、backbone先选再固定、引导5/10验证搜索确实执行。标记为“缺少可定位搜索/运行证据”，不把缺证直接认定为作者未做调参。预测训练循环每轮会计算测试误差（training_process L343—358），但checkpoint分支依据验证损失；这与正文仅最终比较的描述存在工作流差异，不能据此单独断言测试参与选参。
10. **日构建边界不足。** 源码按位置每24行分日，无显式时区、完整日期重建、缺失日保护或分位数method；温度先min-max后构造ECF。正比例归一化通常保持三日均值与分位数的相对符号，但固定常数-1使ECF幅度不直接等于摄氏度实现；不能把两者数值一并称为严格一致。

### C1. Note 5与真实性代码额外差异

E/statistics_analysis.py `extract_event_features` L93—165覆盖Tables 4—5的大部分字段；L137—141先跨8日按小时平均再取负荷峰值/峰值小时，而非整个窗口实际峰值及其时间索引；L143按每一天内部diff，遗漏日界跳变；温度极值幅度用全窗口min，极值小时却用日平均曲线argmin（L151—161），二者可能不对应同一个实际点。

`pairwise_diversity` L171—176实现两两距离均值；`compute_diversity_metric` L178—181直接用特征值，无第16页所述真实训练统计标准化。`compute_feature_group_distances` L234—239也直接对fillna(0)后的描述符计算距离。`compute_mmd_rbf` L206—215为含对角项的MMD²，与式31结构一致；RBF带宽用合成与参考合并后的median heuristic（L187—204），没有固定Train带宽。WD函数L217—232逐描述符后平均，与式30说明基本一致。

这些差异意味着不得直接复制当前脚本并宣称完整复现Note 5。

## D. 对当前v0.2协议的影响

v0.2继续有效：T05-Train为主、T05-Dev为敏感性、T05-All仅回溯；辽宁/赤峰连续72/8/20、辽阳保留Y-A/Y-B；Train与Validation标签前向窗口受边界保护。此报告不更改任何正式定义。

此次补充材料为“max/min日温度、三日sig、前30日背景、目标日赋标签”提供直接证据；正式计算前应将这些证据提交现有审阅门。源码局部测试阈值、错位索引及单日sig不应自动作为本研究规范。

ECF仍是日标签，不必组织完整事件。Table 5的event window描述符可以在日内或获准的固定生成窗口上使用，不引入完整事件合并/事件阶段主评价。原论文8日2通道联合生成不能直接替代三数据集的多变量源—荷适配。

### D1. 可迁移指标候选（仅建议，未实施）

| 原论文指标 | 我们多变量任务可审阅的适配 | 约束 |
|---|---|---|
| 分布描述符+WD/MMD² | 对负荷、风电、PV和各气象变量逐变量统计，并比较联合向量分布 | 使用已核实单位与固定Train统计；冷日参考与全Train参考分别报告 |
| 负荷—温度相关 | 扩展温度—负荷、风速—风电、辐射—PV及源荷间相关 | 辐射缺项不能伪造；常数序列相关不可直接填0后当真实关系 |
| 峰值/极值时刻与时间差 | 日内源荷峰谷、温度最低时刻、相关变量峰谷间隔 | 用实际时间戳，处理同值峰与跨午夜时间差；不同采样步长统一为分钟 |
| 平均/最大ramp | 各目标与净负荷的变化幅度/速率 | 区分每步差和每小时速率，连续窗口不得遗漏日界 |
| q95步数/累计超额 | 日内高负荷持续时长与超额；低风低光候选需另定定义 | 步数转时长；样本自身q95步数近乎固定，建议同时审阅Train固定阈值版本 |
| 累计和 | 固定窗口积分 | 功率单位认证后乘采样间隔才能称能量；原始sum不能跨1h/15min直接比较 |
| 多样性 | Train标准化联合描述符两两距离，配合分布距离 | 多样性大不自动代表真实，需同时检查离群/记忆复制 |
| 下游任务效用 | 后续受控预测比较全时段与ECF寒潮日表现 | 需后续授权；Test不能用于生成筛选或选参 |

可额外审阅物理一致性：源荷代数关系、夜间PV/辐射一致性、源荷与天气条件关系及近邻复制风险。这些是我们新增候选检查，不能归称Note 5已规定；PV负值仍按数据语义审计，不自动剪零。

## E. 需要共同审阅后才能决定的修改事项

1. 冻结日温度的时区、完整性阈值、缺失日规则、分位数method、首尾不可判定范围，以及目标日d与三日/30日窗口的精确索引契约。
2. 确认本研究采用Supplementary Note 1公式的适配实现，并在未来实现中显式传递T05参考身份；不继承测试局部重算或7日错位。
3. 未来二分类分类器、损失和训练参数如何对应v0.2；不因代码三分类而改变当前寒潮/非寒潮决定。引导用概率还是log概率、强度如何验证选择及PC离散规则须单独审阅。
4. 冻结描述符窗口、训练期标准化、距离带宽、物理时距/单位和真实性对照集；决定哪些多变量指标进入后续生成评价。
5. 若需要“论文结果严格复现”而非方法借鉴，需取得作者历史运行配置、T05复用逻辑、采样强度选择记录、分类器权重/优化器身份及调参日志。目前公开快照不足以证明这些历史事实。

本轮交付后停于文献与源码审阅。上述候选修订均未实施；不更改数据切分，不启动ECF、分类器、扩散或预测任务。
