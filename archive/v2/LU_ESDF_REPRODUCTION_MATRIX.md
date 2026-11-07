# Lu ESDF机制核对

依据本地论文、Supplementary Information（PDF页码从1计）、既有一致性审阅和官方提交 `0036608424c12597a4dbebf564842593831d0b54`。下表代码均在欧洲目录 `forecasting_using_generated_samples/`，PJM例外单列。

| 项 | 论文依据 | 固定版本源码 | 实现选择与差异 |
|---|---|---|---|
| 扩散类型 | 补充表1 p5 | generate_new_samples_2D.py L17–47 generate_coldwave_samples | VE/score，零漂移 |
| 正向扰动 | 补充p7 式11 | diff_Model_2D.py L197–200 VESDE.p_0t | 原样本加σ乘独立高斯噪声，双分支共享时间 |
| 日程及先验 | 补充表1 p5 | 同文件 L166–179、202–206 | 1000步，σ=.01至50，先验标准差50 |
| 去噪网络 | 补充表1 p5 | Models_2D.py L82–207 ScoreModel | Fourier 256，四层时序U-Net，双分辨率和缩减通道为适配 |
| 去噪损失 | 补充p7 式12 | diff_Model_2D.py L107–132 sde_loss_fn | 等权分支掩码 DSM，残差σscore+ε。原代码另含分类CE |
| 分类器结构 | 补充表1 p5 | Models_2D.py L38–78 ClassifierModel | 双路CNN 32/64、最大池化、Sigmoid，二分类单logit |
| 训练数据组织 | 补充p3、7 | Dataset_Loader_2D.py L15–96 clear_diff_data/diff_dataloader，Forecasting_model_training.py L115–129 | Lu为(N,2,8,24)，前7日历史、第8日目标。赤峰为1个目标自然日，24×8和96×3，沿用B2标签 |
| 加噪分类 | 补充p7 式11、14 | diff_Model_2D.py L135–161 classifier_fn | 两分支共享VE日程 |
| 分类时间输入 | 补充p7 | Models_2D.py L58、147 | 公开分类器只输入含噪数据，赤峰沿用 |
| 分类损失 | 补充p7 式14–15 | diff_Model_2D.py L130、157 | 论文BCE，源码三类CE。Train日级正类权重作为适配 |
| 输入梯度 | 补充p19–20 式40–42 | diff_Model_2D.py L80–100、381–411 | 采用log概率梯度，源码对概率求梯度 |
| 引导公式 | 正文式3、补充p20 | diff_Model_2D.py L100、411 | VE条件score直接叠加λ∇log p |
| 引导强度 | 补充表1 p5 | 欧洲diff_Model_2D.py L12=0，PJM同文件L12=10 | 候选0/5/10 |
| PC流程 | 补充p8 式16–17 | diff_Model_2D.py L319–346 pc_sampling | 按源码先校正再预测，论文描述先预测 |
| Predictor | 补充p8、p20 | diff_Model_2D.py L208–227、349–359 | 相邻σ²差值作为反向增量方差，末步返回均值 |
| Corrector | 补充表1 p5及p8 | diff_Model_2D.py L363–414 LangevinDynamicsCorrector | SNR .2、一步、VE α=1，分母下限1e-5 |
| 采样步数 | 补充表1 p5 | generate_new_samples_2D.py L25–45 | 合成及正式均1000步 |
| 去噪优化 | 补充表1 p5 | diff_training_2D.py L25–64 train | Adam 1e-4、batch32、至多800轮。源码1e-3及训练损失选点 |
| 分类优化 | 补充p7及表1 | diff_training_2D.py L110–143 classifier_training | 独立参数Adam 1e-4，轮数上限沿用表1。原函数优化器参数对象存在歧义 |
| 随机性 | 补充表1未指定种子 | diff_training_2D.py L14–22，generate_new_samples_2D.py L17–20，diff_Model_2D.py L329–330 | 采用源码种子2，采样显式局部生成器，跨λ共享随机数 |

源码定位见[固定版本](https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting/tree/0036608424c12597a4dbebf564842593831d0b54/forecasting_using_generated_samples)。
