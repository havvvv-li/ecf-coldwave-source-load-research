from pathlib import Path
import sys,platform,json,hashlib
import numpy as np,pandas as pd,scipy,matplotlib
O=Path(__file__).resolve().parents[2];R=O/'07_REPRODUCIBILITY';A=O/'08_RESEARCH_REVIEW';X=O/'06_CROSS_ANALYSIS';G=O/'03_GENERATION_QUALITY'
def load(d,n):return pd.read_csv(d/(n+'.csv'))
def write(p,s):p.write_text(s.strip()+'\n',encoding='utf8')
def tab(d):
    f=d.copy()
    for c in f:
        if pd.api.types.is_float_dtype(f[c]):f[c]=f[c].map(lambda x:f'{x:.2f}' if np.isfinite(x) else '—')
    return '\n'.join(['| '+' | '.join(f.columns)+' |','| '+' | '.join(['---']*len(f.columns))+' |',*['| '+' | '.join(map(str,y))+' |' for y in f.to_numpy()]])
p=O/'04_P1_FORECAST_DIAGNOSTIC'; h=O/'05_P2_H96_DIAGNOSTIC'
pa=load(p,'P1_overall_pairing');ha=load(h,'P2_overall_pairing')
pdaily=load(p,'P1_seed_comparison');hd=load(h,'P2_seed_comparison')
gp=load(G,'generation_physical');gm=load(G,'generation_metrics');gc=load(G,'generation_conditions');div=load(G,'generation_diversity_metrics')
gj=load(G,'generation_joint_metrics')
fz=load(X,'augmentation_formal_metrics')
rows=[]
for (seed,target),group in fz.groupby(['seed','target']):
    idx=group.set_index('method'); column='normalized_mae' if target=='joint' else 'mae'
    for path in ['F','W']:
        for b in [0,1]:
            a,r=idx.loc[path+'2',column],idx.loc[path+str(b),column]
            rows.append(dict(experiment='H96 Weather–History V2',domain='Cold-Val',seed=seed,target=target,path=path,candidate=path+'2',reference=path+str(b),candidate_error=a,reference_error=r,metric=column,delta_pct=100*(a/r-1),generation_pool='M0-W8/3407',source='augmentation_formal_metrics.csv'))
link=pd.DataFrame(rows)
link.to_csv(X/'augmentation_pairwise.csv',index=False,encoding='utf-8-sig')
notes={'wind':('原始生成存在负值和超过训练经验范围的输出，尾部 Ramp 加重，跨日拼接跳变突出。','同路径风电收益按种子检查。增益和质量缺陷并存，无法将单一物理或时序指标解释为决定因素。'),
       'pv':('边际 W1 相对较小。Solar guard 下夜间偏离和掩码外负值仍可同时出现。','完整路径和天气辅助路径的结果方向可能不同。较小边际 W1 不能保证下游改善。'),
       'load':('生成日功率均值与波动偏低，15 min 极端变化幅度较小。','负荷收益受接入路径与参照影响。当下证据支持对负荷幅度校准设独立对照。'),
       'joint':('Sliced-W1 和时滞关系记录联合形态，只有一个固定生成池完成同体系下游配对。','无法估计跨生成器的质量分数与预测收益相关性；P1、P2仅作预测误差的背景。')}
rel=link.assign(quality_signal=link.target.map(lambda k:notes[k][0]),interpretation=link.target.map(lambda k:notes[k][1]),causal_evidence='未识别')
rel.to_csv(X/'generation_forecast_relationships.csv',index=False,encoding='utf-8-sig')
cross=tab(link[(link.target.isin(['wind','pv','load','joint'])) & link.reference.str.endswith('1')][['candidate','reference','seed','target','delta_pct']])
write(X/'cross_analysis_report.md',f"""
# 生成质量与预测效用

下表来自同一生成增强体系，补充路径保持一致，Synthetic 相对 Repeat，负值为改善。联合项为正式综合 nMAE，其余为原生功率单位 MAE 的相对变化。对自然真实对照的完整结果见同级 CSV。

{cross}

- 完整路径生成相对重复寒潮的综合误差在 Seed42 增加 4.6%，在 Seed3407 下降 4.8%。天气辅助生成相对自然真实在两 seed 均退化。当前固定池未显示跨 seed 且同时胜过真实与 Repeat 的综合收益。
- 生成池共享九个气象日。边际、联合和时序异常存在于同一池，无法用下游观察把各项异常的独立作用分开。跨池的正式配对下游数据缺失，质量与效用的跨池相关性无法估计。
- 光伏原始边际距离最小，仍存在夜间与清晨边界问题，且收益随路径变化。风电的大幅跳变与部分下游收益并存。负荷偏低、偏平滑可作为校准假设；当前证据无法区分样本失配、接入信息集与训练效应。
- 联合距离只比较同步三元组的分布，滞后相关和 Ramp 另行评价。联合距离本身不能推出多目标预测改进。
- 直接路径使用真实前一日功率和生成目标日功率。天气辅助路径避免这一拼接，但训练信息集也随之变化，跨路径差值不构成单因素归因。
- P1 对照连续权重，P2 比较共享专属与动态路由，均未施加生成增强。三套体系的指标分别归档。Cold-Val 仅有同一连续过程的三天。
""")
gpv=gp.query("target=='PV'").groupby('source')[['night_n','night_nonzero','night_abs_sum','daylight_negative']].sum()
pvi=gpv.loc['Generated'];pvr=gpv.loc['Real']
pool=gm.query("date=='pooled' and source=='Generated'")
d1=gj.query("date=='pooled' and metric=='sliced_W1'").value.iat[0]
cond=gc.query("(target=='Wind' and condition=='wind_speed') or (target=='PV' and condition=='diffuse_irradiance') or (target=='Load' and condition=='temperature')")
sq=hd.query("method!='O4'").groupby(['method','target']).agg(improved=('MAE_change_pct',lambda s:(s<0).sum()),degraded=('MAE_change_pct',lambda s:(s>0).sum()),ratio=('range_ratio','median'),sd=('sd_ratio','median')).reset_index()
sl=hd.groupby(['method','target']).agg(median_diff_lag_min=('best_diff_lag_min','median'),min_diff_lag_min=('best_diff_lag_min','min'),max_diff_lag_min=('best_diff_lag_min','max')).reset_index()
part=load(p,'P1_period_metrics')
a=part.query("method=='A3' and seed!='mean_42_3407'").groupby(['target','period']).MAE.mean()
b=part.query("method=='A0' and seed!='mean_42_3407'").groupby(['target','period']).MAE.mean()
period=(a-b).rename('A3_minus_A0').reset_index()
ramp_quant=[]
with np.load(G/'generation_input.npz') as inp:
    for v,k in [('truth','Real'),('raw','Generated')]:
        vals=inp[v]; diff=np.diff(vals,axis=-2)
        for i,t in enumerate(['wind','pv','load']):
            ramp_quant.append(dict(source=k,target=t,abs_ramp_p95=np.quantile(abs(diff[...,i]),.95),ramp_n=diff[...,i].size))
rp=pd.DataFrame(ramp_quant)
rp.to_csv(G/'pooled_ramp_summary.csv',index=False,encoding='utf-8-sig')
hdx=hd.query("method!='O4'").sort_values('MAE_change_pct',ascending=False).iloc[0]
dh=hd.query("method=='H3-Dynamic'").sort_values('delta_vs_H2_MAE',ascending=False).iloc[0]
jumps=gp.query("source=='Generated'").groupby('target').jump_above_train.sum()
write(A/'comprehensive_diagnostic_report.md',f"""
# 生成样本质量与寒潮预测误差结构

## A–C　生成器学到的结构和主要缺陷

样本为 M0-W8/3407 固定训练寒潮池，9 个天气日期、每日期 4 条生成轨迹。原有代表曲线取 2 月 15 日，全池诊断使用 36 条轨迹。生成器在同天气样本中保留了非重复的标签轨迹。配对逐时条件响应见下表，生成端先在每小时四点及四 draw 上求均值。负荷总体下偏，从温度相关系数只能读出联合变化方向。

{tab(cond[['source','target','condition','pearson','spearman']])}

{tab(pool[['target','n','mean','sd','W1','W1_train_span']])}

历史 32 投影 Sliced-W1 已按原算法回放；本次 256 投影值为 {d1:.5f}。二者的尺度均为训练量程，投影数和方向不同。四 draw 的同日六配对均无整轨重复，实测三目标时点落在同日四 draw 包络内的比例为 {div.groupby('date').pointwise_envelope_coverage.first().mean():.1%}。包络覆盖是描述统计，受四条轨迹数量限制。

- **风电**：生成风电 15 min 绝对 Ramp 尾部偏重。与真实前日末点拼接后，{jumps['Wind']}/36 条的首点跳变超过训练经验最大值。经验范围只用于诊断覆盖，缺少额定设备容量。
- **光伏**：原始 Solar guard 夜间生成绝对均值 {pvi.night_abs_sum/pvi.night_n:.2f}，实测 {pvr.night_abs_sum/pvr.night_n:.2f}；夜间非零 {int(pvi.night_nonzero)}/{int(pvi.night_n)}，掩码外负值 {int(pvi.daylight_negative)}。夜间标签投影可清除夜间非零；掩码外负值需要独立约束。判断有效发电时段使用原项目的 1% 训练量程阈值。
- **负荷**：全池生成均值和标准差均低于实测；Ramp 尾部也偏弱。绝对变化幅度和峰值误差需要分别报告。

{tab(rp)}

## D–E　预测误差结构

P1 同种子比较连续加权 A3 和均匀监督 A0。百分数是寒潮三日合并 MAE 变化，Ramp MAE 比较相邻 15 min 预测差分与实测差分。功率使用原生计量读数。

{tab(pa.query("method=='A3'")[['seed','target','MAE','baseline_MAE','MAE_change_pct','ramp_MAE','baseline_ramp_MAE']])}

风电和负荷的三日合并 MAE 在两个种子下均下降，光伏方向随种子反转。风电 Seed42 的 Ramp MAE 仍上升。时段差值如下，按两个种子及三天取均值，单种子逐日完整值见 P1 分时段表。负值为 A3 改善。

{tab(period)}

P2 振幅指标以实测为分母。下表统计每个模型的 3 日 × 2 seed 配对，比例低于 1 表示典型日内波动幅度较小。峰值误差、谷值误差和 q05/q95 已单列，范围缩小本身无法区分峰弱还是谷抬高。

{tab(sq)}

P2 相邻差分互相关在 ±120 min 内寻找描述性最优偏移。正值表示预测差分滞后。日内真实快速上升/下降基于训练域绝对差分 90% 分位阈值，事件着色和方向命中见 Ramp 图及表。

{tab(sl)}

在本次诊断的搜索窗口内，风电三个模型的滞后中位数均为正，PV 中位数为零。风电部分日种子达到搜索上界，不能把 82.5–90 min 当作精确固定延迟。结合曲线、最大正负 Ramp 时刻和转折点命中率解读。

## F　模型增益是否稳定

{tab(ha.query("method!='O4'")[['method','seed','target','MAE','baseline_MAE','MAE_change_pct','ramp_MAE']])}

O4 原始 P-Opt 逐点预测与 H 中冻结 O4 副本逐值一致。H2、H3-Dynamic 的风电三日 MAE 在两 seed 均改善，但逐日并非完全一致。H3-Dynamic 的 PV 三日 MAE 两 seed 均下降，负荷均略增；H2 的 PV 方向随 seed 反转。较大退化示例为 {hdx.method} / {hdx.target} / {hdx.date} / Seed {hdx.seed}，相对 O4 为 {hdx.MAE_change_pct:+.1f}%。H3-Dynamic 相对 H2 的较大 MAE 回退为 {dh.date} / {dh.target} / Seed {dh.seed}，差 {dh.delta_vs_H2_MAE:+.2f} 原生功率单位。两种子分别呈现；补充“两种子均值”为指标算术平均，未做预测集成。

## G　质量和效用间的证据

见 [独立跨体系分析](../06_CROSS_ANALYSIS/cross_analysis_report.md)。只有冻结池实际参与增强的 F/W 体系能作对照。边际、动态和联合质量与下游目标表现呈现多处方向不一致。当前结论限于同一生成池和同一次寒潮。

## H　下一步最值得投入的三个对照

1. **PV 目标的物理一致性。** 先确认原始夜间非零的计量口径，再固定日界线、剂量和模型，比较原始样本、仅太阳几何夜间置零、夜间置零加有效白天非负约束。联合报告夜间误差、日出日落边界和白天 PV 下游风险。
2. **风电跨日衔接与 Ramp。** 在同一生成池条件和同路径 Repeat 基线下预先登记衔接控制；同时比较真实前日衔接和天气辅助接入，分别用跨日跳变、日内 Ramp 和峰时偏移验收。
3. **负荷水平与动态幅度。** 用合法 Train 独立校准条件均值、日内范围和 Ramp 尾部，冻结后再检查下游；预测端用同种子 O4 作基线，按日期和时段核验收益以及风光荷间的代价。

图与数据采用逆归一化的源功率单位。缺少物理计量元数据时不换算为 MW，按 0.25 h 积分的日累计偏差单位为源功率单位·h。
""")
write(A/'key_findings.md',f"""
# 关键发现

- 全池共有 36 条轨迹与 9 个独立气象日期。夜间 PV 样本存在偏离，风电跨日拼接和负荷动态偏弱值得优先检查。
- P1 风电和负荷两 seed 的三日合并 MAE 下降。PV 在两个 seed 下表现方向不同，须保留原始结果。
- P2 风电整体收益跨 seed 出现；H3-Dynamic 的 PV 整体也改善，负荷却两 seed 小幅回退。逐日图进一步揭示同一模型不同日期的变化。
- 生成增强的 F/W 研究证据无法从一个冻结池归因到某个质量指标。Cold-Val 三日仅涵盖一个连续寒潮过程。
""")
write(A/'unresolved_questions.md',"""
# 待核实

- 计量单位、倍率、额定容量和原始夜间 PV 非零的测量来源需要原始数据字典或场站记录。
- P1 和 P2 正式逐点成员无 Persistence，也无预测上下区间。其他实验体系的同名基线不可代入。需要同一次冻结评价的正式既有导出才能加入。
- 36 条输出只对应 9 个日期。多样性、联合分布与预测收益的可迁移性需要更多合法气象场景及多生成池、同路径对照。
- 转折匹配允许多个真实转折对应同一个预测转折，表中为容许一个时槽的命中数，适用于诊断而非一对一事件检出率。
""")
write(O/'02_DATA_INTEGRITY_REPORT.md',"""
# 数据完整性和计算口径

- G1 原始池 [9,4,96,3]，顺序为 wind、pv、load。天气 [9,24,8] 与对应日期实测逐值相等，时标为 15 min 和逐小时。draw 为 0–3。原始与裁剪输出均通过 Train-only Scaler 逆变换验算。生成收据、配置及 best.pt 哈希相互绑定。
- P1 3,456 行，P2 5,184 行；两 seed、三个日期、三目标每组各 96 点。Cold-Val 全部目标时点、起报时间、提前量及组内真值核验通过。P2 O4 与 P-Opt 副本逐值一致。
- P1/P2 正式 Phys 总域 MAE、RMSE、Bias 已由逐点数据独立复算，绝对误差门槛 1e-8。正式指标保存在 formal 文件中。所有其余表均为补充诊断。
- G1 分布按各日和全池比较。每日期实测 96 点、生成 384 点；全池分别 864 与 3,456 点。各轨迹等权，每日 draw 数相同。W1 使用经验分布，除以冻结 Train 量程形成无量纲值。三目标 Sliced-W1 使用 256 个固定随机单位方向。历史 32 投影结果另行独立回放。
- 时序差分和相关均在日界内；跨日拼接单列。谱指标以长度 96 日序列去均值后 FFT，k≥24 的能量占非 DC 总能量。峰谷并列取首个时点。高、低功率时长为超过九个训练寒潮日真值 q95 或低于 q05 的时槽数乘以 15 min，含等号。同步联合极端采用真值 q10/q90，罕见组合只作经验覆盖对照。
- 预测 Bias 为预测减实测。R² 在真值常量组置空。日累计误差为残差求和，能量代理为该值乘 0.25 h。Ramp 阈值为 263 训练日 Phys 日内绝对差分 q90。分时段为 00–06、06–12、12–18、18–24。滞后相关先比较日内差分，显著性未检验。双种子均值为先算指标后平均。
- 所有数据读取的日期上界为 2022-11-30。代码和权重仅做身份登记，未导入生产训练程序或加载权重运行推理。
""")
write(R/'environment_and_dependencies.md',f"""
# 运行环境

- {platform.platform()}
- Python {sys.version.split()[0]}
- numpy {np.__version__}，pandas {pd.__version__}，scipy {scipy.__version__}，matplotlib {matplotlib.__version__}
- CPU，Matplotlib Agg，无训练、生成、模型调用或网络步骤。
""")
write(R/'run_commands.md',r"""
# 独立复算

从解压后的包根目录执行以下命令。所有输入子集已在包内。

```powershell
python -B .\07_REPRODUCIBILITY\diagnostic_scripts\generation.py
python -B .\07_REPRODUCIBILITY\diagnostic_scripts\forecast.py
python -B .\07_REPRODUCIBILITY\diagnostic_scripts\report.py
```

在原 runs 目录下的专题包中，可另外运行 `extract.py` 重新验签及提取正式资产。重绘会改写本专题的诊断产物。SVG/PDF 等格式可能受运行环境和时间影响，核对数字结果请使用 CSV 和 JSON。交付清单使用 `sha256  相对路径`。
""")
write(O/'00_START_HERE.md',"""
# 生成样本质量与寒潮预测误差结构联合诊断

1. 阅读 [综合科研报告](08_RESEARCH_REVIEW/comprehensive_diagnostic_report.md) 和 [关键发现](08_RESEARCH_REVIEW/key_findings.md)。
2. 对照 [正式资产清单](01_SOURCE_INVENTORY.md) 与 [数据核验和口径](02_DATA_INTEGRITY_REPORT.md)。
3. G1、P1、P2 分目录保存完整必要输入、诊断和图件。P2 附合法前日功率和目标日天气，所有曲线按逐点预测生成。科研证据的关联分析单列于 06。
4. 阅读 [复算命令](07_REPRODUCIBILITY/run_commands.md) 与 [待核实问题](08_RESEARCH_REVIEW/unresolved_questions.md)。

本次使用固定既有结果。未启动后续训练、微调或生成，Final Test 保持封存。
""")
