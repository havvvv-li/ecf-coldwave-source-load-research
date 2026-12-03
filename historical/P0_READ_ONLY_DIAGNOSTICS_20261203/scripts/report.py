from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];REPO=P.parents[1]
def read(name):return pd.read_csv(P/name)
def write(name,s):(P/name).write_text(s.strip()+'\n',encoding='utf8')
def md(frame,digits=2):
    f=frame.copy()
    for col in f:
        if pd.api.types.is_float_dtype(f[col]):f[col]=f[col].map(lambda v:f'{v:.{digits}f}' if np.isfinite(v) else '—')
    return '\n'.join(['| '+' | '.join(f.columns)+' |','| '+' | '.join(['---']*len(f.columns))+' |',*['| '+' | '.join(map(str,row))+' |' for row in f.to_numpy()]])
a=read('A_PERSISTENCE/PERSISTENCE_METRICS.csv')
metrics=read('B_DYNAMIC/TARGET_DOMAIN_METRICS.csv')
pair=read('B_DYNAMIC/PAIRED_DOMAIN_COMPARISONS.csv')
day=read('B_DYNAMIC/DAILY_DYNAMIC_METRICS.csv')
dc=read('B_DYNAMIC/PAIRED_DAILY_COMPARISONS.csv')
lead=read('B_DYNAMIC/PAIRED_LEAD_COMPARISONS.csv')
path=read('B_DYNAMIC/PATH_ATTRIBUTION.csv')
gate=read('B_DYNAMIC/GATE_DAILY_SUMMARY.csv')
hour=read('B_DYNAMIC/EXISTING_GATE_STATE_HOURLY.csv')
weight=read('C_A3_COVERAGE/WEIGHT_GROUP_SHARES.csv')
month=read('C_A3_COVERAGE/MONTHLY_WEIGHT_COVERAGE.csv')
rank=read('C_A3_COVERAGE/WEIGHT_RANKED_DATES.csv')
status=json.loads((P/'C_A3_COVERAGE/COVERAGE_STATUS.json').read_bytes())
rows=[]
for (domain,method),z in metrics[metrics.method!='Persistence'].groupby(['domain','method']):
    r=dict(domain=domain,method=method)
    for t in ['wind','pv','load']:
        q=z[z.target==t].set_index('seed')
        r[t+' MAE S42 / S3407']=f'{q.loc[42,"MAE"]:.2f} / {q.loc[3407,"MAE"]:.2f}'
    rows.append(r)
model_table=pd.DataFrame(rows)
selected=pair[pair.contrast.isin(['A3 vs A0','O4 vs A3','H1 vs O4','H2 vs H1','H3-Dynamic vs H3-Static','H3-Dynamic vs H2'])]
brief=selected[['contrast','seed','domain','target','MAE_change_percent','ramp_MAE_change_percent']]
brief.to_csv(P/'B_DYNAMIC/KEY_CONTRASTS.csv',index=False)
# Existing metrics are retained, not reinterpreted as new protocol outputs.
summary=day.groupby(['method','seed','domain','target']).agg(days=('date','size'),
    median_phase_lag_min=('best_delta_lag_min','median'),lag_search_boundary_days=('best_delta_lag_min',lambda v:int(v.abs().eq(120).sum())),
    median_zero_lag_delta_correlation=('delta_correlation','median'),mean_sd_ratio=('sd_ratio','mean'),mean_range_ratio=('range_ratio','mean'),
    mean_delta_sd_ratio=('delta_sd_ratio','mean'),mean_residual_Bias=('Bias','mean'),median_residual_acf1=('residual_acf1','median')).reset_index()
summary.to_csv(P/'B_DYNAMIC/PHASE_AMPLITUDE_RESIDUAL_SUMMARY.csv',index=False)
win=dc[(dc.domain=='Cold-Val')&dc.contrast.isin(['A3 vs A0','H2 vs H1','H3-Dynamic vs H3-Static','H3-Dynamic vs H2'])].copy()
win.to_csv(P/'B_DYNAMIC/COLD_VAL_DAILY_FOCUS.csv',index=False)
worst=win.sort_values('MAE_change_percent',ascending=False).groupby('contrast',sort=False).head(2)
lead_focus=lead[(lead.domain=='Cold-Val')&lead.contrast.isin(['A3 vs A0','H2 vs H1','H3-Dynamic vs H3-Static'])]
lead_focus.to_csv(P/'B_DYNAMIC/COLD_VAL_LEAD_FOCUS.csv',index=False)
lead_extremes=lead_focus.sort_values('MAE_change_percent',ascending=False).groupby('contrast',sort=False).head(2)
gate_summary=gate.groupby(['domain','method','seed','target','path']).agg(gate_mean=('gate_mean','mean'),mean_daily_sd=('gate_sd','mean'),
    near_lower_fraction=('near_lower_fraction','mean'),near_upper_fraction=('near_upper_fraction','mean'),near_either_fraction=('near_either_fraction','mean'),
    mean_state_replacement_abs_effect=('state_sensitivity_abs','mean'),ungated_abs_effect=('modulation_delta_abs','mean')).reset_index()
gate_summary.to_csv(P/'B_DYNAMIC/GATE_DOMAIN_SUMMARY.csv',index=False)
state_day=hour[(hour.domain=='Cold-Val')&(hour.method=='H3-Dynamic')&(hour.seed==42)&(hour.target=='wind')].groupby('date')[['T','C','R']].mean().reset_index()
state_day.to_csv(P/'B_DYNAMIC/COLD_VAL_EXISTING_STATE_CONTEXT.csv',index=False)
cold_path=path[(path.domain=='Cold-Val')&(path.group=='all')&(path.target=='joint')]
cold_dyn=summary[(summary.domain=='Cold-Val')&(summary.method.isin(['A3','H2','H3-Dynamic']))]
mean_corr=read('C_A3_COVERAGE/TRAIN_WEIGHT_ERROR_RELATIONSHIPS.csv')
janfeb=month[month.month.isin(['2022-01','2022-02'])]
# Record the actually consulted H model source in the same provenance table.
manifest=read('SOURCE_INPUT_MANIFEST.csv')
bundle=REPO/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
original=pd.read_csv(bundle/'SOURCE_ASSET_MANIFEST.csv').set_index('source_asset_id')
row=original.loc['S00039'];source=REPO/row.archive_path
data=source.read_bytes();assert hashlib.sha256(data).hexdigest()==row.sha256
assert b'mean_state=self.render' in data
if not manifest.source_asset_id.fillna('').eq('S00039').any():
    manifest.loc[len(manifest)]=dict(path=row.archive_path,bytes=len(data),sha256=row.archive_sha256,source_asset_id='S00039',role='existing mean-state intervention affects gate inputs only; model source read without import')
manifest.to_csv(P/'SOURCE_INPUT_MANIFEST.csv',index=False)
run=json.loads((P/'RUN_VERIFICATION.json').read_bytes());run['source_inputs']=len(manifest)
(P/'RUN_VERIFICATION.json').write_text(json.dumps(run,indent=2)+'\n',encoding='utf8')
report=f"""
# ECF P0 综合科研报告

执行输入为 f823b86ccdefb6282d56c734c88c7518864cbc02，分支 research/chifeng-esdf-active。依据冻结的 ECF_REVIEW_NEXT_STEPS_V1.0，本轮完成 P0-A/B/C。所有结果来自归档数据和已有预测；只增加 Persistence 构造和统计诊断。

## 主要判断

- Persistence 的历史功率支持完整。A0/A3 在两个开发域、三个目标、两个种子上的功率 MAE 均低于同口径 Persistence；短时动态优势并未同时成立。
- Cold-Val 中，A3 的风电 Ramp MAE 比 Persistence 高 1.95% / 4.48%，PV 高 8.41% / 37.97%；Load 则低 30.60% / 36.64%。此处按 Seed42 / Seed3407 列示。功率水平改善与变化过程改善需要分别判断。
- 同检查点路径干预显示 H2/H3 的共享支路贡献会随目标及 Seed 改变。H3 的门控发生了变化，已有干预也显示变化会影响输出；现有误差表尚未支持共享—专属协同的稳定增益。
- A3 把 7.08% 权重分配给 9 个 Cold 日，把 23.78% 分配给 21 个高严重度非 Cold 日。1–2 月约占合法训练日期 22.14%，占权重 46.54%。权重扩展到标签之外，同时有明显季节集中。

## P0-A　同体系 Persistence 审计

归档原始开发数组 S00014 的连续时间支持为 2022-01-01 00:00 至 2022-11-30 23:45；334×96 个时点，三个功率目标均有限，所需历史无缺口。History input audit 对 71 个目标日期和三个目标逐日登记，首个 Ordinary Val 日使用 9 月 20 日，Cold-Val 的 11 月 28/29/30 日分别使用 11 月 27/28/29 日。历史时间与目标时间严格相差 24 h。

原模型历史使用冻结的 Phys 标签功率。Persistence 复制该前一自然日同刻输入，再按目标日冻结夜间掩码把 PV 置零，并对非夜间 PV 做非负预测投影。Wind 和 Load 沿用前日读数。历史输入已经按历史日掩码处理，目标日投影独立施加。未使用目标日实际功率构造预测。

起报时刻为前日 23:45，最后一个历史采样时刻恰好等于起报时刻。因而本审计确认时间支持在原协议“零延迟功率可用”的假设下合法。归档未提供量测时标代表瞬时值或区间统计的说明，也未提供数据到达延迟，无法认证现场 23:45 读数是否能当刻发布。Cold-Val 前两天已经观测到的功率可以合法成为后一天的历史输入。

Persistence 为确定性计算，用 seed=0 记录一次，再分别与两个模型 Seed 配对。每目标 Ordinary Val 有 68 个有效日期、6528 点，Cold-Val 有 3 个有效日期、288 点。三目标合计分别 19584 和 864 个评价值。

{md(a[['domain','target','valid_dates','n','MAE','RMSE','Bias','R2','ramp_MAE','ramp_RMSE']])}

[完整基线指标](A_PERSISTENCE/PERSISTENCE_METRICS.csv) 还包括原协议的归一化 MAE、日峰值误差、日累计电量代理误差、Ramp/Non-Ramp 时段的功率 MAE。PV 有效白天按原规则“非夜间且真值大于 1% Train PV 量程”统计，见 [有效白天表](B_DYNAMIC/PV_EFFECTIVE_DAYLIGHT.csv)。

[A0/A3 对 Persistence 配对表](A_PERSISTENCE/A0_A3_VS_PERSISTENCE.csv) 显示，Cold-Val 的 A3 Wind MAE 分别比 Persistence 低 77.74% / 86.49%，PV 低 44.71% / 15.27%，Load 低 70.85% / 69.71%。Persistence 风电/负荷在寒潮日的失配很大，而 A0/A3 还使用目标日 Oracle-weather，因此该对照不能单独归因到某个预测结构。Persistence 的低 PV Ramp 误差也可能与延续日前平滑日形有关，仍需同时读功率水平和峰值指标。

## P0-B　分目标和评价域

以下单元格按 Seed42 / Seed3407 给出 MAE，单位为源功率单位。Ordinary Val 与 Cold-Val 分开列示。

{md(model_table)}

[完整目标域表](B_DYNAMIC/TARGET_DOMAIN_METRICS.csv) 保留 MAE、RMSE、Bias、R²、Ramp MAE/RMSE、方向命中率及峰谷统计。[受控对照表](B_DYNAMIC/KEY_CONTRASTS.csv) 用候选相对同 Seed 基线的变化百分比，负值表示误差下降。A3 对 A0、H2 对 H1、Dynamic 对 Static 才分别对应监督、去相关及状态输入的主要配对。O4/H1 与前阶段的竞争还包含追加训练预算和结构变化。

A3 的 Cold-Val 风电和负荷 MAE 两 Seed 都改善，PV 随 Seed 反转；Ordinary Val 风电改善，但 PV 均有代价、Load 有 Seed 差异。H2 的 Cold-Val 联合收益掩盖了相对 H1 的 Wind MAE 代价；H3-Dynamic 相对 Static 的整体差距小，与 H2 比较的方向也随 Seed/目标变化。完整比较保留每个 Seed，未以最佳种子或联合均值替代。

![总体与动态误差](figures/F01_LEVEL_VS_RAMP.png)

图 1 的横轴是功率 MAE 变化、纵轴是 15 min Ramp MAE 变化。左上象限表示功率水平改善同时 Ramp 退化。图中不同颜色是三个既定主要对照，圆/方形分别为两个 Seed。该图揭示 A3 Wind 的整体收益和动态收益存在分离，也显示去相关和动态门控的收益主要位于较小范围。

### 逐日与 Lead 分段

逐日原始量和全部模型见 [逐日动态表](B_DYNAMIC/DAILY_DYNAMIC_METRICS.csv)，Cold-Val 的主要对照见 [逐日焦点表](B_DYNAMIC/COLD_VAL_DAILY_FOCUS.csv)。以下列出每个对照中 MAE 百分比退化较大的两项，同时给出绝对变化，以免小分母造成误导。

{md(worst[['contrast','seed','date','target','MAE_delta','MAE_change_percent','ramp_MAE_change_percent']])}

Lead 沿用原协议的 00–06h、06–12h、12–18h、18–24h，对应目标日第 1–24、25–48、49–72、73–96 点。由于起报在前一日 23:45，实际 lead 分别为 15–360、375–720、735–1080、1095–1440 分钟。分段与全部 96 个时效指标见 [分段表](B_DYNAMIC/LEAD_SEGMENT_METRICS.csv) 和 [逐时效表](B_DYNAMIC/LEAD_POINT_METRICS.csv)。

{md(lead_extremes[['contrast','seed','target','segment','MAE_delta','MAE_change_percent']])}

这些时效与固定时钟位置重合，不能把分段差异直接解释为“随预测距离增加而退化”；日内辐照和用电时段也同时改变。PV 夜间成对 MAE 为零时，百分比置空。

### 峰谷、Ramp、相位及残差

每日峰谷幅度误差为预测极值减实测极值，发生位置误差为同日首个极值位置之差×15 min。全域表中的时间误差取绝对值后跨日平均，逐日表保留符号。日累计误差乘 0.25 h 后作为电量代理，未将原计量单位擅自改写为 MW/MWh。PV 谷值常由夜间共同零值决定，其发生时刻不适合作为白天动态质量证据。

Ramp 在日内相邻点计算，跨日不参与。快速上升/下降采用原冻结 Train 绝对差分 q90 的严格大于阈值；方向命中只对实测非零差分计数，Ramp 方向命中进一步限制为超过阈值的点。方向命中改善须和幅值误差一起解释，极少量事件不作显著性判断。

相位使用原有差分互相关诊断，在 ±8 个 15 min 时槽内寻找最大相关，正值为预测差分滞后；相同相关优先较小绝对位移。零方差序列置空，未通过移动预测重新评价模型。以下逐 Seed 保留 Cold-Val 三日的中位偏移及搜索边界计数。

{md(cold_dyn[['method','seed','target','median_phase_lag_min','lag_search_boundary_days','mean_sd_ratio','mean_range_ratio','mean_delta_sd_ratio','median_residual_acf1']])}

[相位/振幅/残差摘要](B_DYNAMIC/PHASE_AMPLITUDE_RESIDUAL_SUMMARY.csv) 和逐日表表明，目标之间的动态缺陷不同。Cold-Val 中，A3/H2/H3-Dynamic 的 Wind 日内差分标准差比值约 1.37–1.74，同时同刻差分相关的逐日中位数约 0.02–0.07，表现为变化幅度并未不足、但变化位置对齐很弱。Load 的差分标准差比值约 0.53–0.64，存在明显变化幅度衰减；PV 约 0.75–1.00，主日形相位中位数为零，但幅值误差与 Seed 反转仍在。残差相邻相关较高，表明误差包含持续结构。风电的最优偏移多处触及 ±120 min 搜索边界，因此不能把窗口内最优值当作精确固定物理延迟。PV 的日形和 Wind/Load 的短时差分应分开解释。没有据此校正预测或选择检查点。

### H2/H3 的同 Checkpoint 路径归因

原 PATH_ABLATIONS 的 normalized 模式在本报告记为 Full，其余为 Shared-only、Private-only、Baseline。Baseline 是关闭两条 H 新路径后恢复冻结 O4。同一 Checkpoint 的开关保留原门控和参数，区别于重新训练分支。

{md(cold_path[['method','seed','Full','Shared_only','Private_only','Baseline','shared_increment_percent']],digits=6)}

[完整分目标和逐日归因](B_DYNAMIC/PATH_ATTRIBUTION.csv) 定义 shared_increment_at_private=Full−Private-only、private_increment_at_shared=Full−Shared-only。正值表示在另一支路已开启的条件下增加该支路会提高误差。H2 Seed3407 和 H3-Dynamic Seed42 的联合结果都出现共享增量为正，说明不利贡献有真实的同检查点证据。共享支路在其他 Seed 和目标上又可能提供帮助，不能笼统判为全局无用。

记录的 interaction=Full−Shared−Private+Baseline 是绝对误差尺度的非加性差，并不能单凭其符号证明潜在表示互补或训练负迁移机制。当前证据支持条件性的分支响应归因，尚缺重新训练的反事实来识别优化过程中的负迁移。

![路径干预](figures/F02_PATH_INTERVENTIONS.png)

图 2 对每个目标、模型和 Seed 分别用其 O4 误差归一。共享独开时的负面响应、私有路径的主导收益及 Full 的组合代价可以逐目标核查。

### H3 门控是否有效变化

直接复用归档的逐小时门控与 T/C/R 过程表示，没有新识别天气阶段。原定义的三个状态分箱仍为 [0,1/3)、[1/3,2/3)、[2/3,1]。Cold-Val 各日的冻结状态均值如下。

{md(state_day,digits=4)}

[门控逐日表](B_DYNAMIC/GATE_DAILY_SUMMARY.csv)、[状态分箱表](B_DYNAMIC/EXISTING_STATE_BIN_SUMMARY.csv) 和 [同小时误差配对](B_DYNAMIC/H3-Dynamic_GATE_ERROR_ALIGNED.csv) 保留目标、日期、Seed 和共享/专属路径。接近边界沿用 |g−1|≥0.45，分别记录下边界与上边界，避免把两者都称作上限饱和。

已有 mean_state 干预将同日门控条件替换为日平均过程表示，保持其他隐藏特征不变；ungated 将倍率设为 1。表中的输出绝对变化已逆标准化，属于原始输出空间，未作为新的预测误差。其非零值证实门控状态影响了输出，不能推导变化带来改善。同日 mean_state 替换的平均输出绝对变化在 Wind 约 0.23–0.41、PV 约 0.03–0.04、Load 约 0.22–0.90 源功率单位，说明所检查点的小时条件变化带来的直接输出差异幅度有限。Static 与 Dynamic 训练后的参数也不同，其总误差差值不能全部归于这项条件变化。原路径 MAE 和小时误差关系仍显示目标与 Seed 依赖。

![门控与状态](figures/F03_EXISTING_GATE_STATE.png)

图 3 显示部分门控靠近边界、日内变化较小，也有些路径在降温转换附近波动。灰区为原近边界阈值；虚线为同构 Static Checkpoint，实线为 Dynamic。当前 H3 是逐小时条件倍率，无额外可学习递推状态。有效“改变了输出”与有效“降低了目标误差”需要分别表述。

## P0-C　A3 权重覆盖

合法 Train 目标为 262 日，所有权重沿用冻结表，没有计算新秩或调整 lambda。

{md(weight,digits=6)}

权重均值为 1，最大值 {rank.A3_weight.max():.6f}，ESS={status['ESS']:.6f}，相对 ESS={status['relative_ESS']:.6f}。Cold 权重份额约为自然 Cold 日比例的 2.06 倍；高严重度非 Cold 日仅约占日期 8.02%，却取得 23.78% 权重。权重并未只落在 Cold 标签日。

最大单日约占 {100*status['top1_weight_share']:.2f}% 权重，前 10/20 日占 {100*status['top10_weight_share']:.2f}% / {100*status['top20_weight_share']:.2f}%。1–2 月合计 {100*janfeb.sample_share.sum():.2f}% 日期、{100*janfeb.weight_share.sum():.2f}% 权重。既存在对冬季低温支持的强调，也存在季节与严重度相互关联的限制。该分布本身不能证明收益由某几天引起。

最高权重日期如下，全部排序及权重主要分位数见 [排序表](C_A3_COVERAGE/WEIGHT_RANKED_DATES.csv) 和 [分位数表](C_A3_COVERAGE/WEIGHT_QUANTILES.csv)。

{md(rank.head(10)[['rank','date','cold','high_non_cold','severity','A3_weight','cumulative_weight_share']],digits=4)}

![训练权重覆盖](figures/F04_WEIGHT_COVERAGE.png)

图 4 同时展示月份的日期份额、权重份额与按权重降序的累积比例。[实际训练曝光表](C_A3_COVERAGE/ACTUAL_TRAIN_EXPOSURE_SHARES.csv) 另计自然抽样实际消费的加权窗口份额，避免把“日期静态权重”与“实际训练监督曝光”混为同一个数。

### 同日期 Train 误差配对的范围

归档包含 9 个 Train Cold 日和 21 个高严重度非 Cold 日的 A0/A3 最终预测，正好支持 30/262 日的合法逐日配对。其余 232 日缺少已归档逐点 Train 误差，不新增 Forward 补齐。[同日期表](C_A3_COVERAGE/TRAIN_PAIRED_WEIGHT_ERRORS.csv) 连接冻结权重、Cold 标签、严重度与同 Seed 的 MAE 差。

{md(mean_corr,digits=4)}

在这 30 日中，两个 Seed 的权重与 Wind 的 A3−A0 误差差值呈负相关，Pearson 约 −0.61 / −0.55，表明已选高权重日期的 Wind 拟合收益较大。这组相关性仅描述已选择的 30 日训练拟合表现，样本本来就偏向 Cold 和严重度高的日期，不能外推为全 Train，更不能作为“权重对误差的因果效应”。权重与 Val 日期没有强行配对，开发域整体改善及某日退化分别报告。当前证据不足以确认 A3 的验证收益由少数训练日期主导。

## 证据限制和交付结论

1. Persistence 的时序和数值支持完整，可作为本体系基线，但延迟日志缺失，保留零延迟假设；Oracle-weather 比较尚未体现真实预报天气误差。
2. Cold-Val 三日为同一连续过程，两个随机种子不足以支持跨事件稳定性或统计显著性结论。
3. 功率单位认证仍缺失，全部绝对指标使用源功率单位。PV 夜间零值使部分峰谷时刻与方向指标需要谨慎解释。
4. 原有路径干预只提供 MAE/nMAE，缺少各干预路径的逐点预测时，不反推 Ramp 或相位。已完成 Full 模型的动态分析和原干预表的 MAE 归因，未新增 Forward。
5. 原有 T/C/R 小时状态和门控支持过程响应描述，尚无独立冻结的事件阶段标签；沿用现有状态分箱，不新增复杂阶段识别。
6. 训练权重与误差只在已存的 30 个相同 Train 日期配对，其余 232 日明确缺失。
7. 所有关键输入记录在 [源清单](SOURCE_INPUT_MANIFEST.csv)，每个图表对应具体 CSV。原始正式结果保持原身份，本包新增基线与统计均标为 P0 补充分析。

P0-A、P0-B、P0-C 已完成。整体功率水平收益、目标专属收益、短时动态收益和局部退化均分别有表可核对。现有证据不支持将 H3 的小幅联合变化概括为稳定的动态机制优势。本轮至此停止，等待独立科研审阅。
"""
write('P0_COMPREHENSIVE_REPORT.md',report)
write('README.md',"""
# ECF P0 只读诊断

输入 HEAD f823b86ccdefb6282d56c734c88c7518864cbc02。

先读 [综合报告](P0_COMPREHENSIVE_REPORT.md)，再按 A_PERSISTENCE、B_DYNAMIC、C_A3_COVERAGE 中的指标表复核。四张图仅用于说明水平与动态误差分离、路径干预、权重覆盖和门控状态。SOURCE_INPUT_MANIFEST 保留原始 source_asset_id 与实际读取文件 SHA256。PARAMETERS 定义补充统计口径。

在现有仓库根执行以下命令即可复算，依赖 numpy、pandas、matplotlib。所有脚本只读取固定 CSV/NPZ，不导入生产模型。

~~~powershell
python -B historical/P0_READ_ONLY_DIAGNOSTICS_20261203/scripts/analyze.py
python -B historical/P0_READ_ONLY_DIAGNOSTICS_20261203/scripts/figures.py
python -B historical/P0_READ_ONLY_DIAGNOSTICS_20261203/scripts/report.py
~~~

重新导出会更新本包的补充产物，历史原件保持原身份。完整性检查见 SHA256SUMS.txt 和 ACCEPTANCE.json。Fit、Forward、Generation、Final Test access 均为 0。
""")
write('P0_RESEARCH_LOG.md',"""
# P0 科研日志 · 2026-12-03

- 输入 HEAD f823b86ccdefb6282d56c734c88c7518864cbc02，已先快进同步当前活动分支，保留其他窗口审阅提交。
- 读取冻结 P0 任务书、相关审阅结论、数据字典和源资产索引，限定 A0/A3/O4/H1/H2/H3-Static/H3-Dynamic 及权重/门控资产。
- P0-A 完成：合法前日同刻功率构造 Persistence；两域历史完整，起报端点保留零延迟假设。
- P0-B 完成：Full 逐点预测复算；既有同 Checkpoint 路径 MAE 及门控状态只读统计。未执行生成这些诊断的原生产函数。
- P0-C 完成：冻结权重的分组/月度/ESS/排序、实际曝光份额，以及 30 个同日期 Train 误差配对。232 日期的 Train 误差缺失单列。
- 不新增 Fit、Forward、Generation，Final Test 访问为 0。未读取其他项目的实验数据，未进行后续兼容性审计。
- 图表、关键源 SHA256 和结果说明集中保存在本专题。最终 Commit 和远端验签由发布回执记录。
""")
write('P0_HANDOFF.md',"""
# P0 交接

P0_A_B_C_COMPLETE / INDEPENDENT_SCIENTIFIC_REVIEW_PENDING / FINAL_TEST_SEALED。

主入口为 P0_COMPREHENSIVE_REPORT.md。Persistence 的两域可用性成立于原零延迟功率假设，功率 MAE 对比已补齐。后续审阅需要重点区分功率水平收益与 Ramp 收益、共享路径的条件贡献与训练负迁移、门控输出变化与误差收益、静态日权重与真实消费曝光。

已知缺口为实际量测发布延迟日志、232 个 Train 日误差、各路径干预的逐点动态输出以及独立事件阶段标签。缺口不影响已完成的 P0 结果。所有本轮运行边界和补充指标定义见 PARAMETERS、RUN_VERIFICATION 和科研日志。后续研究安排等待研究者及 ChatGPT 审阅。
""")
print('P0 comprehensive report and handoff written')
