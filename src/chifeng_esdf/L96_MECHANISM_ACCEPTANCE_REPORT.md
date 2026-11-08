# L=96 机制验收说明

验收使用合成张量或合成时间序列。记录包括同规范共享噪声、分类梯度和缺失掩码、M0/M1 DSM 前后向与参数更新、1000步 Predictor–Corrector、配对初始化、形状和嵌套窗口、分类器折训练与断点恢复。采样基准由解析 score 和线性 logit 控制，实际 U-Net 和 CNN 同时执行以测资源；该测试仅验证机制与耗时。

验收详情见 results/evidence/v3-pretrain-final/L96_MECHANISM.json 与 REGRESSION.log。真实寒潮指导效果和预测增益须由授权后的真实实验独立检验。
