# 实验身份及边界

- A3 为 CA R2，A0 复用 Cold-State R1 的 S1-REF 两 seed；A3 真实 Train-only 严重度加权，2000 步、Batch40。T/C/R 为冻结秩，未重拟合映射。
- O4 为 P-Opt，原 A3 的 2000 步检查点冻结，新增 P4 过程适配训练 2000 步，累计 4000 步。O4 没有输出锚定损失。
- H2_H3 为 H 双路径 R1，O4 两 seed 为冻结底座。H1 为共享与目标专属隐藏残差；H2 加固定 0.01 去相关及方差护栏；H3-Static/H3-Dynamic 同形六路有界门控，Dynamic 使用逐小时 P4 表示，无额外可学习递推。追加 2000 步，累计 6000 步。H4 对照保留。
- AUG 为 H96 Weather–History V2。F0/F1/F2 完整路径分别为 Natural/Repeat/Synthetic；W0/W1/W2 补充样本走天气辅助路径。两 seed，2000 步，每步 34 个真实日加 6 个补充日。仅同体系、同路径、同 seed 配对。
- 目标日天气为 Oracle-weather 实况条件，前日功率假定起报可用。Cold-Val 为 2022-11-28–30 同一次连续过程。Ordinary Val 68 天，Train 263 天、合法历史预测目标 262 天，Final Test 封存。
- WCSL 为 M0-W8/Seed3407，9 天×4 draw。MS-CGDM 仅有文献与实现比较，未找到作者正式实现及复现实验。
