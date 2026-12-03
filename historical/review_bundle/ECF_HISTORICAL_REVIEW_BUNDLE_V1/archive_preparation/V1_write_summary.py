from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent; H=O.parents[1]/'historical'
def write(p,s):p.write_text(s.strip()+'\n',encoding='utf8')
v=json.loads((O/'verification.json').read_bytes())
a=pd.read_csv(O/'ECF_HISTORICAL_ASSET_INVENTORY_LOCAL_ONLY.csv').fillna('')
a=a.drop(columns='original_path').rename(columns={'repository_locator':'original_path'})
a['original_path']='本地仓库相对路径: '+a.original_path
a.loc[len(a)]={'asset_id':'UNRESOLVED-MS-CGDM','experiment_id':'MS-CGDM','experiment_name':'MS-CGDM 作者实现与复现实验','asset_status':'NOT_FOUND','scientific_value':'论文和本项目实现矩阵可追溯；未定位可核验作者源码、权重、复现实验收据或轨迹','associated_report':'src/chifeng_esdf/LU_REPRODUCTION_AND_ADAPTATION_MATRIX.md'}
a.to_csv(H/'ECF_HISTORICAL_ASSET_INVENTORY.csv',index=False,encoding='utf8')
a.query("sha256!=''")[['asset_id','experiment_id','original_path','file_size','sha256']].to_csv(H/'ECF_HISTORICAL_SHA256_MANIFEST.csv',index=False,encoding='utf8')
counts=v['asset_counts']; g=v['gen_checks']
j=pd.read_csv(O/'joint_metrics.csv')
w=j.query("experiment=='H2' and domain=='Cold-Val'").pivot(index='method',columns='seed',values='joint_nMAE').reindex(['O4','H1','H2','H3-Dynamic','H4'])
w['mean']=w.mean(axis=1)
expect=[.079162,.078423,.077349,.077519,.079008]
np.testing.assert_allclose(w['mean'],expect,atol=5e-7,rtol=0)
table='\n'.join(f'| {i} | {r[42]:.9f} | {r[3407]:.9f} | {r["mean"]:.6f} |' for i,r in w.iterrows())
t=pd.read_csv(O/'target_metrics.csv')
k=t.query("domain=='Cold-Val' and (experiment=='H2' or (experiment=='A3' and method in ['A0','A3']))").copy()
ramp=k.query("method in ['H2','H3-Dynamic']").pivot(index=['seed','target'],columns='method',values='ramp_MAE')
rt='\n'.join(f'| {s} | {tg} | {r.H2:.2f} | {r["H3-Dynamic"]:.2f} |' for (s,tg),r in ramp.iterrows())
a3=k.query("experiment=='A3'").pivot(index=['seed','target'],columns='method',values='MAE')
at='\n'.join(f'| {s} | {tg} | {r.A0:.2f} | {r.A3:.2f} | {100*(r.A3/r.A0-1):+.2f}% |' for (s,tg),r in a3.iterrows())
write(H/'ECF_HISTORICAL_RESULT_REVIEW.md',f"""
# 历史结果复核

Cold-Val 为同一次连续寒潮的三个自然日。以下为最终检查点的 96 点预测 Phys 口径。MAE、RMSE 来自原逐点真值与预测，R²为补充复算。联合 nMAE 先按各目标 Train 功率跨度归一，再对三目标及全部时间点等权平均。两个种子先独立算指标，再取均值。整体比较覆盖 Cold-Val 与 Ordinary Val；逐日及原始预测保留本地。

## 连续严重度权重 A3 对均匀监督 A0

| Seed | 目标 | A0 MAE | A3 MAE | 变化 |
| --- | --- | --- | --- | --- |
{at}

A0 复用正式 S1-REF，A3 保持同输入骨干与自然采样，训练日最低温、6 h 降温与 72 h 暴露按冻结训练秩平均，指数权重经 Train-only 校准。结果确认风电两 seed 改善约 12.3% 和 31.6%，负荷同向，PV 跨 seed 反转。

## O4 至 H 系列

| 方法 | Seed 42 | Seed 3407 | 两种子均值 |
| --- | --- | --- | --- |
{table}

五项均值均与历史记录在六位小数范围内一致。O4 使用 P4 多尺度过程结构，冻结已有 A3 主干和预测头，只训练新过程适配器，O4 锚定损失系数为 0。输出教师 L1 锚定属于 O3/O6。O4 的两套正式归档可追溯到同种子检查点。

H2 使用 O4 冻结底座、共享残差和三条目标专属残差，以 0.01 加权相关平方及方差护栏。H3-Dynamic 使用六路有界门控，逐小时 8 维 P4 过程表示驱动各目标共享/专属残差倍率，再对齐至 15 min。门控逐小时求值，当前实现未引入额外可学习递推状态。H3-Static 保持门控形状但切断小时动态过程输入。

| Seed | 目标 | H2 Ramp MAE | H3-Dynamic Ramp MAE |
| --- | --- | --- | --- |
{rt}

H3-Dynamic 的联合误差较 H2 在 Seed42 略高，在 Seed3407 略低。风电的动态改善主要在 Seed3407，PV 与负荷的比较也随种子与指标变化。现有结果支持机制探索，尚不足以证明普遍动态增益。

## 生成和下游效用

正式 M0-W8/3407 有 9×4 条原始生成轨迹，每条 96×3。风电超经验最大跨日跳变 **{g['wind_above_empirical_jump']}/36**；太阳几何夜间 PV 非零 **{g['pv_night_nonzero']}**，掩码外负值 **{g['pv_outside_night_negative']}**。生成负荷均值/标准差/Ramp P95 为 {g['load_means'][0]:.2f}/{g['load_sds'][0]:.2f}/{g['load_ramp_p95'][0]:.2f}，对应真实 {g['load_means'][1]:.2f}/{g['load_sds'][1]:.2f}/{g['load_ramp_p95'][1]:.2f}，采用源功率单位。

H96 Weather–History V2 的 F/W 六组有正式结果和逐点输出。完整路径生成组相对重复寒潮的联合误差为 Seed42 +4.6%、Seed3407 −4.8%。同路径、同 seed 的变化不一致，无法建立普遍生成增强收益。正式八臂生成质量包可做横向生成比较，其余生成池缺少同协议下游对照。
""")
write(H/'ECF_HISTORICAL_ASSET_RECOVERY_REPORT.md',f"""
# ECF 历史实验资产恢复回执

任务 ECF-HISTORICAL-EXPERIMENT-ASSET-RECOVERY-V1-20261203。状态 HISTORICAL_ASSET_RECOVERY_COMPLETE / SCIENTIFIC_REVIEW_PENDING。

| 实验 | 文件登记数 | 正式逐点预测及真值 | 两域指标 | 最终检查点 | 配置及代码 | 状态 |
| --- | ---: | --- | --- | --- | --- | --- |
| A3 | {counts['A3']} | 有 | 有 | 两种子 | 有 | COMPLETE |
| O4 | {counts['O4']} | 有 | 有 | 两种子 | 有 | COMPLETE |
| H2 | {counts['H2']} | 有 | 有 | 两种子 | 有 | COMPLETE |
| H3-Dynamic | {counts['H3']} | 有 | 有 | 两种子 | 有 | COMPLETE |

登记数按每个实验关联文件计，H2/H3 共享评价与源码，各自登记。最终权重为正式收据绑定的原文件。本地保留原始数据、完整绝对路径清单、复算脚本、代表曲线及逐日表，见本地 runs/ECF_HISTORICAL_ASSET_RECOVERY_20261203。正式文件留在原位置。公开范围仅限本目录白名单的去本机路径登记、方法说明、脱敏整体汇总和 SHA256，既有私有仓库足以容纳归档。

正式 M0-W8/3407、增强试验和 11 月 22 日诊断包均已定位。后者原 ZIP CRC、逐成员清单及本地副本验证通过。WCSL 36 条原始数值与诊断输入逐值一致。经定位的 ESDF ABC 早期实际结果单列，当前本地 v3 活动代码、早期 H=1 运行和后续 H96 生成及预测均为各自协议。作者 MS-CGDM 源码、复现模型权重及正式运行未找到。另缺预测区间、同协议 Persistence 和可独立认证的功率计量元数据。

远端为 havvvv-li/ecf-coldwave-source-load-research，私有，默认 main。核查时 main 为 53a92a607d87ddcbc02db1c7ac782b98a37a1dc5，活动分支为 b184eee86c7b21fe08b56f0a1fa6dd48a95f42d5。本地活动头 a5bc078，保留其未发布 ESDF 工程历史。所列治理文件已查阅，本仓库及直接父目录未找到 AGENTS.md。任务依据本轮任务书。未改动冻结协议、活动代码、历史实验或 Final Test。
""")
files=sorted(H.glob('ECF_*'))
write(H/'RELEASE_ALLOWLIST.csv','path,sha256,bytes,handling\n'+'\n'.join(f'historical/{p.name},{hashlib.sha256(p.read_bytes()).hexdigest()},{p.stat().st_size},sanitized metadata and aggregate only' for p in files))
