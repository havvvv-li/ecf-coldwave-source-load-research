# VE score与采样推导

令 σ(t)=0.01·5000^t，t∈[0,1]，g(t)=σ(t)√(2 log 5000)。漂移为0。正向核 x_t=x₀+σε，天气和源荷共享t并独立采ε。网络末端除σ，接口直接返回score。训练每支在有效位置平均 (σsθ+ε)²，两支等权。分类器使用同一噪声过程的联合样本，独立优化。

反向初始化取标准差50的高斯。1000个离散σ从0.01到50。第i步差值 Δ=σᵢ²−σᵢ₋₁²，i=0取前项0。Predictor均值 z+Δscore_cond，非末步再加√Δ ξ，末步返回均值。

score_cond=sθ+λ∇z log sigmoid(Cφ(z)−log 28)。权重训练与解析偏移校正不保证真实概率校准。引导只求当前输入梯度，冻结去噪与分类参数。λ=0省略梯度计算。每步Corrector先做一次 z+ηscore_cond+√(2η)ξ，η=2(0.2‖ξ‖/max(‖score_cond‖,1e−5))²，范数为联合向量逐样本范数的批均值。更新后重新求score做Predictor。

固定源码参考 diff_Model_2D.py 的 VESDE.sde、p_0t、discretize L187–227，pc_sampling L319–346、ReverseDiffusionPredictor L349–359、LangevinDynamicsCorrector L363–414。补充材料第7、8、19–20页和表1给出机制和参数。源码概率梯度与正文对数概率梯度的差异以正文为准。
