# 输出与恢复

固定根为 runs/esdf_l96_abc。批准文件放在根外，保留原字节。

| 层 | 产物 |
|---|---|
| 运行 | RUN_IDENTITY.json、TIMINGS.jsonl 和进程锁 |
| A | seed3407、seed42 内的 M0/M1/classifier best/latest 与校验侧车、逐轮日志、内部折检查点、验证报告、样本及 Scaler 身份；A-seed*.json 与 A_ARTIFACTS.json |
| B | generated 下12目录，各含完整联合与目标日 raw/clipped 数组、概率、样本 ID、初始噪声数组及摘要、PC轨迹与文件哈希；B-*.json 与 B_ARTIFACTS.json |
| C | quality/quality.json、quality/C_ARTIFACTS.json 和 C_COMPLETE.json |

同一启动命令追加 --resume。已完成的 A 组件、B 组合、C 报告核验后复用。尚未发布的 B/C 组合从确定的初始随机流重算，正式发布是目录原子重命名。崩溃留下的尝试目录单独保留，不当作正式结果。已发布却不完整、封存收据不一致、失去身份或 checkpoint/SHA 损坏时停止；先核验可信恢复点。损失波动或生成效果差不会触发自动重跑或改变参数。
