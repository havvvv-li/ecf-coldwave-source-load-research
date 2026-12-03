# 文献、官方实现及赤峰适配

本地 Lu 正文15页和补充27页已提取全文。正文 SHA256 636bf4dc72f4b631b86d80bfe23afa1ed6b8a7ac6de71c6197c4c2094ad9e6ca，补充 d183f088b81572f14ecc805436fa83b81fc2361cd0dfc5226a25962a448f6056。固定官方 checkout HEAD 核对为 0036608424c12597a4dbebf564842593831d0b54。上一轮逐项源码定位和版本差异随包放在 evidence/V2_LU_MATRIX.md 与 evidence/V2_LU_DIFFERENCES.md。

| 内容 | 文献 | 固定代码证据 | v3 |
|---|---|---|---|
| 极端定义与目标日 | Note 1 p3 | 欧洲 Dataset_Loader_2D.py、Forecasting_model_training.py 的窗口与目标索引差异 | 使用认证 B2 日标签，不复制官方装载缺陷 |
| VE 与 Score | 表1 p5、Note 3 pp7–8 | diff_Model_2D.py VESDE、sde_loss_fn | 保留 σ=.01·5000^t、DSM、1000步；双分辨率掩码，同日同轮次共享加噪联合状态 |
| 网络和数据形状 | 表1 p5 四层 U-Net、双层 CNN | Models_2D.py ScoreModel、ClassifierModel；装载器前7日及第8目标日 | v2 四层双分辨率、M0/M1参数保留，L+96改造，二值 CNN |
| 训练 | Note 3 p7 的二元分类损失 | diff_Model_2D.py L107–132 的默认 ScoreModel 路径同时优化分类 CE，diff_training_2D.py 另有分类入口 | v2 独立分类器，9/252的权重28，无显式t，两个固定种子；保留表1的800轮、批32、Adam、1e−4和 SNR .2 作为扩散预备配置 |
| 条件 score | 正文式3、Note 7 pp19–20 | 欧洲 diff_Model_2D.py L12 的 numda=0；PJM=10，公开函数对概率求导 | 采用公式 log p 输入梯度，Lu 表1候选为5/10；0为赤峰无引导对照 |
| PC | Note 3 p8 | diff_Model_2D.py pc_sampling L319–346、Predictor 和 LangevinCorrector | 保留代码先 Corrector 再 Predictor、相邻方差差、SNR .2 |
| 下游 | Note 3 pp8–10、Note 4 pp11–12 | Forecasting_model_training.py 独立装载和训练 | v3 为三个 H=1 TCN、Train+合成的受控增强，未复刻论文表征解耦与预测网络 |
| 质量 | Note 5 pp13–16 | 固定源码统计分析及上一轮差异审阅 | v2 指标延续，独立分列 Train Cold 和 Cold-Val；增加三目标、变量关系与配对对照 |

参考 [Lu 正文](https://www.nature.com/articles/s41467-026-77014-0)、[固定官方源码](https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting/tree/0036608424c12597a4dbebf564842593831d0b54)。

研究者指定的桌面 Wang PDF（16页，SHA256 3e8c9decc8ad477dad5e8aa2bec8686d3595b2cbefe9a0dedb8a260c4d8ddc19）第10页 Table 3 可定位 Input window size=225，未提供足以复原其长度选择的对照过程。当前用其作为预注册候选之一，预测模型与特征由赤峰 H=1 协议定义。[CGAN 论文](https://www.sciencedirect.com/science/article/pii/S0360544225026337)

研究者指定的桌面 Zhang PDF（13页，SHA256 fa3773b28f3a39c1753aefa9b728641a129046db495bf968481111f12bc0840e）第8页案例 描述北方某市2022年15分钟35,040源荷点和七天气量。建模将风、光、荷视为动态关系节点。本项目用其作为三目标相关结构的参照，不能由文本确定其数据与本项目工作簿同源或证明其作者源码细节。未定位可核实的原实现。[MS-CGDM 论文](https://doi.org/10.1016/j.energy.2025.138492)

