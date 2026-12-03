from pathlib import Path
O=Path(__file__).resolve().parents[2]/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
def write(name,s):(O/name).write_text(s.strip()+'\n',encoding='utf8')
write('recompute.py',r'''
"""Read fixed CSV/NPZ only. No model imports, inference or optimizer updates."""
from pathlib import Path
import argparse,json,hashlib,gzip
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def readcsv(name):return pd.read_csv(ROOT/name,float_precision='round_trip')
def metric(a):
    a=a.sort_values(['date','lead'])
    e=a.y_pred_phys-a.y_true
    delta=a.groupby('date',sort=False).y_pred_phys.diff()-a.groupby('date',sort=False).y_true.diff()
    den=((a.y_true-a.y_true.mean())**2).sum()
    return dict(n=len(a),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(e.to_numpy()**2)),Bias=e.mean(),R2=1-np.sum(e.to_numpy()**2)/den if den else np.nan,
                Ramp_MAE=abs(delta).mean(),Ramp_RMSE=np.sqrt(np.mean(delta.dropna().to_numpy()**2)),n_ramp=delta.notna().sum())
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-assets',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    parts=readcsv('POINTWISE_PARTITIONS.csv'); arrays=[]
    for row in parts.itertuples():
        p=ROOT/row.path;assert sha(p)==row.sha256
        a=pd.read_csv(p,float_precision='round_trip')
        assert len(a)==row.rows and a.date.max()<'2022-12-01'
        arrays.append(a)
    frame=pd.concat(arrays,ignore_index=True)
    k=['experiment','method','seed','domain','target']
    assert not frame.duplicated(k+['timestamp']).any()
    assert frame.groupby(k+['date']).size().eq(96).all()
    params=json.loads((ROOT/'FROZEN_METRIC_PARAMETERS.json').read_bytes())
    spans=dict(zip(params['targets'],params['train_power_span']))
    tr=[];dr=[]
    for keys,a in frame.groupby(k,sort=False):
        meta=dict(zip(k,keys))
        tr.append(dict(**meta,**metric(a),normalization_span=spans[meta['target']]))
        for date,b in a.groupby('date',sort=False):
            dr.append(dict(**meta,date=date,**metric(b),energy_error_native_unit_h=.25*(b.y_pred_phys-b.y_true).sum()))
    target=pd.DataFrame(tr);daily=pd.DataFrame(dr)
    joint=target.assign(normalized=target.MAE/target.normalization_span).groupby(k[:-1]).normalized.mean().reset_index(name='joint_nMAE')
    def same(actual,expected,keys,cols):
        both=actual.merge(expected,on=keys,validate='one_to_one',suffixes=('_recomputed','_stored'))
        assert len(both)==len(actual)==len(expected)
        for c in cols:np.testing.assert_allclose(both[c+'_recomputed'],both[c+'_stored'],atol=1e-8,rtol=0,equal_nan=True)
    cols=['n','MAE','RMSE','Bias','R2','Ramp_MAE','Ramp_RMSE','n_ramp']
    same(target,readcsv('TARGET_METRICS.csv'),k,cols)
    same(daily,readcsv('DAILY_METRICS.csv'),k+['date'],cols+['energy_error_native_unit_h'])
    saved=readcsv('JOINT_METRICS.csv').query("seed_aggregation=='individual'").copy()
    saved['seed']=saved.seed.astype(int);same(joint,saved,k[:-1],['joint_nMAE'])
    target.to_csv(args.output/'TARGET_METRICS.csv',index=False)
    daily.to_csv(args.output/'DAILY_METRICS.csv',index=False)
    joint.to_csv(args.output/'JOINT_METRICS_INDIVIDUAL.csv',index=False)
    gen=readcsv('WCSL_GENERATED_TRAJECTORIES.csv')
    assert len(gen)==3456 and gen.generation_id.nunique()==36 and gen.weather_background_id.nunique()==9
    assert gen.groupby('generation_id').size().eq(96).all()
    np.testing.assert_array_equal(gen.pv_phys,np.where(gen['mask'].astype(bool),0,gen.pv))
    for t in ['wind','load']:np.testing.assert_array_equal(gen[t],gen[t+'_phys'])
    manifest=readcsv('SOURCE_ASSET_MANIFEST.csv')
    row=manifest[manifest.original_locator.str.endswith('GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122/03_GENERATION_QUALITY/generation_input.npz')].iloc[0]
    with np.load(REPO/row.archive_path,allow_pickle=False) as d:
        raw=d['raw'];truth=d['truth'];night=d['night'].astype(bool)
        np.testing.assert_array_equal(gen[['wind','pv','load']].to_numpy(),raw.reshape(-1,3))
        jumps=abs(raw[:,:,0]-d['prev'][:,None,:])
        diagnostics=dict(wind_jump_above_train_max=int((jumps[...,0]>d['train_jump'][:,0].max()).sum()),
                         pv_night_nonzero=int(((raw[...,1]!=0)&night[:,None,:]).sum()),pv_outside_night_negative=int(((raw[...,1]<0)&~night[:,None,:]).sum()),
                         load_mean_generated=float(raw[...,2].mean()),load_mean_real=float(truth[...,2].mean()),
                         load_sd_generated=float(raw[...,2].std()),load_sd_real=float(truth[...,2].std()),
                         load_ramp_p95_generated=float(np.quantile(abs(np.diff(raw[...,2],axis=-1)),.95)),
                         load_ramp_p95_real=float(np.quantile(abs(np.diff(truth[...,2],axis=-1)),.95)))
    assert diagnostics['wind_jump_above_train_max']==24 and diagnostics['pv_outside_night_negative']==103
    augmented=joint[joint.experiment=='AUG'];contrasts=[]
    for seed in [42,3407]:
        def get(m):return augmented[(augmented.method==m)&(augmented.seed==seed)&(augmented.domain=='Cold-Val')].joint_nMAE.iat[0]
        change=100*(get('F2')/get('F1')-1)
        np.testing.assert_allclose(change,4.611830907878445 if seed==42 else -4.795127539148892,atol=1e-8,rtol=0)
        contrasts.append(dict(seed=seed,comparison='F2 vs F1 Cold-Val joint_nMAE',change_percent=change))
    if args.verify_assets:
        for row in manifest.drop_duplicates('archive_path').itertuples():
            p=REPO/row.archive_path;assert sha(p)==row.archive_sha256 and p.stat().st_size==row.archive_bytes
            h=hashlib.sha256();opener=gzip.open if row.encoding=='gzip' else open
            with opener(p,'rb') as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            assert h.hexdigest()==row.sha256
    result=dict(status='PASS',pointwise_rows=len(frame),target_rows=len(target),daily_rows=len(daily),joint_rows=len(joint),
                generation_diagnostics=diagnostics,augmentation_contrasts=contrasts,assets_verified=bool(args.verify_assets),
                fit_calls=0,forward_calls=0,generation_calls=0,final_test_accesses=0)
    (args.output/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
''')
write('restore_originals.py',r'''
"""Restore byte-identical original assets from deduplicated archive objects."""
from pathlib import Path
import argparse,gzip,shutil,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[2]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--group')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);base=a.output.resolve()
table=pd.read_csv(ROOT/'SOURCE_ASSET_MANIFEST.csv').fillna('')
if a.group:table=table[table.experiment_groups.str.split('|').map(lambda g:a.group in g)]
for row in table.itertuples():
    relative=Path(row.original_locator)
    assert not relative.is_absolute() and '..' not in relative.parts
    out=(base/relative).resolve();assert out.is_relative_to(base)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        assert hashlib.sha256(out.read_bytes()).hexdigest()==row.sha256
        continue
    src=REPO/row.archive_path;opener=gzip.open if row.encoding=='gzip' else open
    with opener(src,'rb') as f,out.open('xb') as dest:shutil.copyfileobj(f,dest)
    assert hashlib.sha256(out.read_bytes()).hexdigest()==row.sha256
print('Restored',len(table),'byte-identical original assets')
''')
write('DATA_DICTIONARY.md',"""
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
""")
write('EXPERIMENT_PROTOCOLS.md',"""
# 实验身份及边界

- A3 为 CA R2，A0 复用 Cold-State R1 的 S1-REF 两 seed；A3 真实 Train-only 严重度加权，2000 步、Batch40。T/C/R 为冻结秩，未重拟合映射。
- O4 为 P-Opt，原 A3 的 2000 步检查点冻结，新增 P4 过程适配训练 2000 步，累计 4000 步。O4 没有输出锚定损失。
- H2_H3 为 H 双路径 R1，O4 两 seed 为冻结底座。H1 为共享与目标专属隐藏残差；H2 加固定 0.01 去相关及方差护栏；H3-Static/H3-Dynamic 同形六路有界门控，Dynamic 使用逐小时 P4 表示，无额外可学习递推。追加 2000 步，累计 6000 步。H4 对照保留。
- AUG 为 H96 Weather–History V2。F0/F1/F2 完整路径分别为 Natural/Repeat/Synthetic；W0/W1/W2 补充样本走天气辅助路径。两 seed，2000 步，每步 34 个真实日加 6 个补充日。仅同体系、同路径、同 seed 配对。
- 目标日天气为 Oracle-weather 实况条件，前日功率假定起报可用。Cold-Val 为 2022-11-28–30 同一次连续过程。Ordinary Val 68 天，Train 263 天、合法历史预测目标 262 天，Final Test 封存。
- WCSL 为 M0-W8/Seed3407，9 天×4 draw。MS-CGDM 仅有文献与实现比较，未找到作者正式实现及复现实验。
""")
write('REPRODUCTION_GUIDE.md',"""
# 独立复核

包内脚本读取固定 CSV/NPZ，需要 Python、numpy、pandas。图重绘另需 scipy、matplotlib、Pillow。

~~~powershell
python -B historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/recompute.py --output runs/review_recomputed --verify-assets
python -B historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/restore_originals.py --output runs/restored_history --group DIAG
python -B runs/restored_history/runs/GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122/07_REPRODUCIBILITY/diagnostic_scripts/generation.py
python -B runs/restored_history/runs/GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122/07_REPRODUCIBILITY/diagnostic_scripts/forecast.py
~~~

recompute.py 不导入生产模型。restore_originals.py 恢复原件，已有文件时校验 SHA256。去掉 --group 可恢复全部原件。原训练入口只供身份审阅。

SOURCE_ASSET_MANIFEST 中 archive_path 相对仓库根。小文件 identity，大表 gzip；解压后的 SHA256 与原件一致。同字节只存一份。原件中的历史本地路径原样保留，使用 manifest 映射定位。

GitHub 读取工具先读 TARGET_METRICS、JOINT_METRICS、WCSL_GENERATED_TRAJECTORIES 和 SOURCE_ASSET_MANIFEST，再按 POINTWISE_PARTITIONS 索引读取完整分表。大 CSV 可指定行范围。
""")
write('README.md',"""
# ECF 历史科研复核包 V1

先读 DATA_DICTIONARY、EXPERIMENT_PROTOCOLS 和 BUILD_VERIFICATION。TARGET_METRICS、JOINT_METRICS、DAILY_METRICS 和 WCSL_GENERATED_TRAJECTORIES 可直接分析。原始 CSV、Checkpoint、配置、日志和源码通过 SOURCE_ASSET_MANIFEST 定位。正式指标与补充复算分别保存。独立重算、原件恢复和图重绘见 REPRODUCTION_GUIDE。
""")
print('review tools written')
