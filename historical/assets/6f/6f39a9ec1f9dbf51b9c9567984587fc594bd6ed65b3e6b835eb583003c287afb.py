from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[2]; B=O.parent
R=O/'07_REPRODUCIBILITY'; G=O/'03_GENERATION_QUALITY'
P=O/'04_P1_FORECAST_DIAGNOSTIC'; H=O/'05_P2_H96_DIAGNOSTIC'; X=O/'06_CROSS_ANALYSIS'
for d in (G,P,H,X,O/'08_RESEARCH_REVIEW'): d.mkdir(exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_bytes())
def canon(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def csv(p,d): d.to_csv(p,index=False,encoding='utf-8-sig')
def write(p,s): p.write_text(s,encoding='utf-8')
sources=[]
def source(p,role,expected=None):
    h=sha(p)
    if expected is not None: assert h==expected,(p,h,expected)
    sources.append(dict(path=str(p),role=role,sha256=h,bytes=p.stat().st_size))
    return p
prod=B/'CHIFENG_H96_H_DUALPATH_PRODUCTION_READY_R1'
spec=prod/'src/h96_data.py'
source(spec,'G1/P2 数据身份、时间映射及 Phys 定义')
import ast
constants={}
for node in ast.parse(spec.read_text()).body:
    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
        key=node.targets[0].id
        if key=='EXPECTED':
            expected={(constants[k.id] if isinstance(k,ast.Name) else ast.literal_eval(k)):ast.literal_eval(v) for k,v in zip(node.value.keys,node.value.values)}
            break
        constants[key]=ast.literal_eval(node.value)
wc=B/'WEATHER_CONDITIONED_SOURCE_LOAD_DIFFUSION_RESUMABLE_20261110/formal_output/W8_3407'
rc=read(source(wc/'train_cold_COMPLETE.json','G1 生成完成收据',expected['train_cold_COMPLETE.json']))
tr=read(source(wc/'TRAIN_COMPLETE.json','G1 模型训练完成收据'))
assert tr['binding']=={k:rc['binding'][k] for k in tr['binding']}
source(wc/'best.pt','G1 正式权重，仅哈希',tr['files']['best.pt'])
for name,h in rc['files'].items(): source(wc/name,'G1 生成池附属资产',h)
for n in ('run.py','RUN_IDENTITY.json'):
    p=(wc.parents[1]/n if n.endswith('.py') else prod/'wcsl'/n)
    source(p,'G1 生成实现与配置',expected.get(n))
    if n.endswith('.json'): (G/n).write_bytes(p.read_bytes())
source(wc/'train_cold.npz','G1 固定原始生成池',expected['train_cold.npz'])
for n in ('TRAIN_COMPLETE.json','train_cold_COMPLETE.json','train_cold_streams.json'):
    (G/n).write_bytes((wc/n).read_bytes())
historical=source(B/'WCSL_EIGHT_ARM_QUALITY_EVALUATION_20261111/M0-W8_3407_train_cold_raw_historical_quality.json','G1 历史正式 W1/Sliced-W1')
formal=read(historical)
write(G/'formal_w1_reference.json',json.dumps({k:formal[k] for k in ['joint_sliced_w1','pooled_w1','within_day_w1']},indent=2))
source(historical.parent/'quality.py','G1 历史正式距离算法')
def asset(n): return source(prod/'data'/n,'G1/P2 冻结输入或尺度',expected[n])
scale=read(asset('diffusion_scaler_seed3407.json'))
with np.load(wc/'train_cold.npz',allow_pickle=False) as z,np.load(asset('CHIFENG_TRAIN_ORDINARY_VAL_NATIVE.npz'),allow_pickle=False) as n,np.load(asset('REAL_PV_PHYS_DEVELOPMENT.npz'),allow_pickle=False) as v:
    d=z['dates']; a=z['raw']; weather=z['weather']; draw=z['draw']
    train=n['split']=='Train'; ii=np.flatnonzero(train&(n['labels']==1)); nd=n['dates'].astype('datetime64[D]')
    assert a.shape==(9,4,96,3) and weather.shape==(9,24,8) and np.array_equal(draw,np.arange(4))
    assert np.array_equal(nd[ii],d) and np.array_equal(n['weather_hourly'][ii],weather)
    assert np.array_equal(n['power_times'][ii].astype('datetime64[m]'),d[:,None]+np.arange(96)*np.timedelta64(15,'m'))
    assert np.array_equal(n['weather_times'][ii].astype('datetime64[m]'),d[:,None]+np.arange(24)*np.timedelta64(1,'h'))
    assert np.allclose(a,z['normalized'].astype(float)*scale['y_range']+scale['y_min'],atol=1e-9,rtol=0)
    assert np.allclose(z['clipped'],np.clip(z['normalized'],0,1).astype(float)*scale['y_range']+scale['y_min'],atol=1e-9,rtol=0)
    assert v['time'].max()<np.datetime64('2022-12-01') and np.array_equal(v['time'].reshape(-1,96)[:,0].astype('datetime64[D]')[:len(nd)],nd)
    night=v['mask'].reshape(-1,96); power=v['values'].reshape(-1,96,17)
    truth=n['power_15min'][ii]
    cal=power[:len(nd),:,:3][train]
    th=np.quantile(abs(np.diff(cal,axis=1)),.9,axis=(0,1))
    assert [v for x in read(wc/'train_cold_streams.json') for v in x['dates']]==d.astype(str).tolist()
    np.savez_compressed(G/'generation_input.npz',dates=d,draw=draw,raw=a,truth=truth,normalized=z['normalized'],clipped=z['clipped'],weather=weather,night=night[ii],threshold=th,train_min=cal.min((0,1)),train_max=cal.max((0,1)),span=scale['y_range'],prev=n['power_15min'][ii-1,-1],train_jump=np.abs(cal[1:,0]-cal[:-1,-1]))
    np.savez_compressed(H/'development_conditions.npz',target_dates=v['time'].reshape(-1,96)[-3:,0],weather_hourly=power[-3:,::4,3:11],prior_day_power=power[-4:-1,:,:3],target_time=v['time'].reshape(-1,96)[-3:],night=night[-3:])
write(R/'parameters.json',json.dumps(dict(ramp_threshold=th.tolist(),random_projection_seed=3407,projections=256,targets=['wind','pv','load'],seed_ids=[42,3407],min_date='2022-11-28',max_date='2022-11-30',power_unit='native source power unit'),indent=2))
dates=['2022-11-28','2022-11-29','2022-11-30']
def formal_prediction(name,folder,methods,out,review='research_review'):
    p=B/folder; q=p/review
    complete=read(source(p/'COMPLETE.json',name+' 运行完成')); identity=read(source(p/'RUN_IDENTITY.json',name+' 冻结配置和资产'))
    plan=identity.get('plan',identity)
    assert complete['status']=='COMPLETE' and canon(plan)==complete['plan_sha256']
    assert plan.get('final_test','SEALED')=='SEALED'
    for f,info in complete['fits'].items():
        if any(f==m+'-S'+str(s) for m in methods for s in [42,3407]): assert info['step']==2000
    for n,j in [('RUN_IDENTITY',identity),('COMPLETE',complete)]:
        write(out/f'{name}_{n}.json',json.dumps(j,ensure_ascii=False,indent=2))
    if (q/'COMPLETE.json').exists():
        manifest=read(source(q/'COMPLETE.json',name+' 正式评价收据'))['files']
    else:
        manifest=read(source(q/'RESEARCH_COMPLETE.json',name+' 正式评价收据')).get('files',{})
    local=pd.read_csv(source(q/'Cold-Val_POINTWISE.csv',name+' 末步 Phys 逐点数据',manifest.get('Cold-Val_POINTWISE.csv')),float_precision='round_trip')
    assert sorted(local.date.unique())==dates
    dt=local[local.method.isin(methods)].copy()
    idx=['date','target_time','target','lead_minutes','method','seed']
    assert not dt.duplicated(idx).any()
    assert dt.groupby(['method','seed','date','target']).size().eq(96).all()
    assert set(dt.seed)=={42,3407} and set(dt.method)==set(methods)
    assert dt.groupby(idx[:4]).truth.nunique().eq(1).all()
    assert (pd.to_datetime(dt.target_time)-pd.to_datetime(dt.issue_time)).dt.total_seconds().div(60).eq(dt.lead_minutes).all()
    assert np.array_equal(dt.lead_minutes,(pd.to_datetime(dt.target_time).dt.hour*60+pd.to_datetime(dt.target_time).dt.minute+15))
    met=pd.read_csv(source(q/'METRICS.csv',name+' 正式评价表',manifest.get('METRICS.csv')))
    met=met.query("domain=='Cold-Val' and method in @methods")
    for f in ('TWO_SEED_MEAN_METRICS.csv','TWO_SEED_MEANS.csv'):
        if (q/f).exists():
            s=pd.read_csv(source(q/f,name+' 正式两种子均值'))
            if 'domain' in s and 'method' in s: csv(out/f'{name}_formal_{f}',s.query("domain=='Cold-Val' and method in @methods"))
    other=sorted(set(local.method)-set(methods))
    return dt,met,other
p,pm,pother=formal_prediction('P1','CHIFENG_H96_COLD_AWARE_TRAINING_R2_FORMAL',['A0','A3'],P)
h,hm,hother=formal_prediction('P2','CHIFENG_H96_H_DUALPATH_FORMAL_R1',['O4','H2','H3-Dynamic'],H)
o,om,oother=formal_prediction('POPT','CHIFENG_H96_POPT_FORMAL',['O4'],H)
k=['method','seed','target','target_time']
pd.testing.assert_frame_equal(o.sort_values(k).reset_index(drop=True),h[h.method.eq('O4')].sort_values(k).reset_index(drop=True),check_exact=True)
for dt,met,dir,label in ((p,pm,P,'P1'),(h,hm,H,'P2')):
    for (m,s,t),a in dt.groupby(['method','seed','target']):
        row=met.query("view=='phys' and group=='all' and method==@m and seed==@s and target==@t").iloc[0]
        e=a.phys-a.truth
        np.testing.assert_allclose([abs(e).mean(),(e.pow(2).mean())**.5,e.mean()],[row.mae,row.rmse,row.bias],rtol=0,atol=1e-8)
    csv(dir/f'{label}_formal_metrics.csv',met)
    csv(dir/f'{label}_pointwise_input.csv',dt)
gen=B/'CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_FORMAL_V2'
review=next(gen.glob('*REVIEW'))
gm=pd.read_csv(source(review/'METRICS.csv','增强研究正式指标，独立体系'))
gc=source(gen/'COMPLETE.json','增强研究正式运行收据')
gi=source(gen/'RUN_IDENTITY.json','增强研究计划与配置')
complete=read(gc); identity=read(gi)
assert complete['status']=='COMPLETE' and canon(identity.get('plan',identity))==complete['plan_sha256']
csv(X/'augmentation_formal_metrics.csv',gm.query("domain=='Cold-Val' and view=='phys' and group=='all' and method in ['F0','F1','F2','W0','W1','W2']"))
for d,names in [(B/'CHIFENG_H96_COLD_AWARE_TRAINING_PRODUCTION_READY_R2',['RESEARCH_PROTOCOL.md','src/ca.py']),(prod,['H_EVALUATION_SPEC.md','H_MODEL_SPEC.md','H_RESEARCH_PROTOCOL.md']),(B/'CHIFENG_H96_POPT_PRODUCTION_READY',['POPT_RESEARCH_PROTOCOL.md','POPT_EXPERIMENT_MATRIX.csv'])]:
    for f in names:
        if (d/f).is_file():
            q=source(d/f,'模型规格或评价实现')
            if q.suffix in ('.md','.csv'): (R/q.name).write_bytes(q.read_bytes())
write(R/'source_manifest.json',json.dumps(sources,ensure_ascii=False,indent=2))
write(O/'01_SOURCE_INVENTORY.md','# 正式资产清单\n\n首次定位后验签。路径和 SHA256 如下。\n\n'+'\n'.join(f"- {x['role']}，已找到。\n  - `{x['path']}`\n  - `{x['sha256']}`" for x in sources)+'\n\nO4 在 P-Opt 原始正式评价和 H 正式评价中均存在。逐点身份完全一致，P2 使用 H 版本以同表配对。P1 使用 CA R2 完成结果，与有相同模型名称的其他试验分开。P2 同表没有 Persistence 成员，P1 同表也没有。预测区间未在两套正式逐点输出中找到。\n')
print('verified',len(sources),len(p),len(h))
