# 数据字典

POINTWISE_PREDICTIONS 保存全表；POINTWISE_PARTITIONS.csv 列出按体系、开发域及种子的完整分表，可直接由 GitHub 文件工具读取。全表超过 95 MiB 时采用 CSV.gz，分表保持 CSV。

| 字段 | 含义 |
| --- | --- |
| experiment | A3、O4、H2_H3、AUG，分别对应独立正式评价体系 |
| method | 原始正式方法名称；A0 为复用的同结构参考 |
| seed | 原始种子 42 或 3407 |
| domain | Ordinary Val 或 Cold-Val |
| target | wind、pv、load，原始目标顺序 |
| timestamp / date | 原 CSV 的目标时点及自然日，北京时间，无时区重解释 |
| lead | 原提前量，分钟，15–1440 |
| y_true / y_pred_raw / y_pred_phys | 原始正式 CSV 逆归一化数值，使用源功率单位。预测 Phys 令 PV 夜间为零、其余 PV 取非负 |
| valid_mask | 1，所选正式评价点均有限且可评价，无补点或插值 |
| source_asset_id | 原始表的 SOURCE_ASSET_MANIFEST.csv 主键 |
| mask（生成表） | 1 为冻结太阳几何夜间 |
| wind/pv/load（生成表） | 冻结生成器原始逆归一化输出 |
| *_phys（生成表） | 冻结生成标签处理，仅 PV 夜间置零。非夜间负 PV 原样保留 |
| processing_version | frozen_label_phys_night_zero_only；与预测端非负投影区分 |

TARGET_METRICS、DAILY_METRICS 使用 Phys；Bias=预测−真值。R² 分母为该组真值离均差平方和，常量组记缺失。Ramp MAE/RMSE 为日内相邻 15 min 差分误差，跨日不计。Energy 为误差求和乘 0.25 h。JOINT_METRICS 为三目标 MAE 除以 263 天真实 Train 量程后等权平均。mean_42_3407 是指标均值，未集成预测。缺少原始计量元数据，源功率单位尚未独立认证为 MW。

FORMAL_TARGET_AND_JOINT_METRICS 保留原有正式 group/view 定义；补充逐日诊断和 R² 另表。浮点 round_trip 读写，重算门槛 atol=1e-8、rtol=0。
