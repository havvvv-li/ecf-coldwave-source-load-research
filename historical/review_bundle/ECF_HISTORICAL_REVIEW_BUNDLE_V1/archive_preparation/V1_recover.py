from pathlib import Path
import json, hashlib, zipfile, shutil
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent; B=O.parent
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for s in iter(lambda:f.read(1048576),b''):h.update(s)
    return h.hexdigest()
def j(p):return json.loads(p.read_bytes())
def csv(p,x):pd.DataFrame(x).to_csv(O/p,index=False,encoding='utf-8-sig')
rows=[]; cache={}
def add(e,p,role,seed='',split='',kind='',expected=None,task='',status='COMPLETE'):
    p=Path(p); h=cache.get(p)
    if h is None: h=cache[p]=digest(p)
    if expected: assert expected==h,(p,expected,h)
    base=p.relative_to(B.parent).as_posix() if p.is_relative_to(B.parent) else '../'+p.relative_to(B.parent.parent).as_posix()
    rows.append(dict(asset_id=f'ECF-{len(rows)+1:04d}',experiment_id=e,experiment_name=names.get(e,e),task_id=task,original_path=str(p),repository_locator=base,filename=p.name,file_type=p.suffix.lstrip('.'),file_size=p.stat().st_size,sha256=h,seed=seed,model_version=version.get(e,e),data_split=split,checkpoint_type=kind,associated_report=report.get(e,''),asset_status=status,scientific_value=role,remarks='收据验签' if expected else '源文件哈希'))
names=dict(A3='连续低温严重度监督',O4='冻结 A3 的多尺度过程适配',H2='共享专属弱去相关',H3='动态状态条件门控',WCSL='M0-W8/3407 正式训练寒潮生成',AUG='H96 Weather–History V2 六组增强',DIAG='2026-11-22 联合诊断',ESDF='赤峰 ESDF ABC v3')
version=dict(A3='CA R2',O4='P-Opt O4',H2='H dualpath R1 / H2',H3='H dualpath R1 / H3-Dynamic')
report={k:'GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122' for k in ['A3','O4','H2','H3','WCSL','AUG']}
CA='CHIFENG_H96_COLD_AWARE_TRAINING'; HP='CHIFENG_H96_H_DUALPATH'; PP='CHIFENG_H96_POPT'
hprod=B/(HP+'_PRODUCTION_READY_R1')
with np.load(hprod/'data/REAL_PV_PHYS_DEVELOPMENT.npz',allow_pickle=False) as z:
    assert z['time'].max()<np.datetime64('2022-12-01')
    span=np.ptp(z['values'].reshape(-1,96,17)[:263,:,:3],axis=(0,1))
domains=['Cold-Val','Ordinary Val']; targets=['wind','pv','load']
cfg={
'A3':(CA+'_R2_FORMAL',CA+'_PRODUCTION_READY_R2','A3',['A0','A3'],['RESEARCH_PROTOCOL.md','TRAIN_ONLY_WEIGHT_CALIBRATION.json','SAMPLING_AND_WEIGHT_AUDIT.csv','src/ca.py','src/cold_weights.py','A0_BASELINE_IDENTITY.md']),
'O4':(PP+'_FORMAL',PP+'_PRODUCTION_READY','O4',['A3','O4'],['POPT_OPTIMIZATION_AND_ANCHOR_SPEC.md','POPT_EXPERIMENT_MATRIX.csv','src/popt_models.py','src/p_models.py','src/p_process_features.py']),
'H2':(HP+'_FORMAL_R1',HP+'_PRODUCTION_READY_R1','H2',['O4','H1','H2','H3-Dynamic','H4'],['H_MODEL_SPEC.md','H_LOSS_SPEC.md','H_EXPERIMENT_MATRIX.csv','src/h_model.py','src/h_loss.py','src/h_evaluate.py']),
'H3':(HP+'_FORMAL_R1',HP+'_PRODUCTION_READY_R1','H3-Dynamic',['O4','H2','H3-Static','H3-Dynamic'],['H_MODEL_SPEC.md','H_LOSS_SPEC.md','H_EXPERIMENT_MATRIX.csv','src/h_model.py','src/h_evaluate.py'])}
results=[]; daily=[]; joint=[]; checkpoints={}
for e,(folder,pre,m,methods,files) in cfg.items():
    p=B/folder;prod=B/pre;q=p/'research_review'
    c=j(p/'COMPLETE.json'); identity=j(p/'RUN_IDENTITY.json'); plan=identity.get('plan',identity)
    assert c['status']=='COMPLETE' and sha(json.dumps(plan,sort_keys=True,separators=(',',':')).encode())==c['plan_sha256']
    for f in ('COMPLETE.json','RUN_IDENTITY.json'):add(e,p/f,'正式运行/冻结配置')
    add(e,q/'COMPLETE.json','正式评价收据')
    for f in files:add(e,prod/f,'实现、设计或冻结分配')
    for s in (42,3407):
        fid=m+'-S'+str(s); f=p/fid; r=j(f/'COMPLETE.json')
        assert r==c['fits'][fid] and r['step']==2000
        add(e,f/'COMPLETE.json','训练完成收据',s,task=fid)
        add(e,f/'checkpoint.pt','最终权重与恢复状态',s,kind='final',expected=r['checkpoint_sha256'],task=fid)
        checkpoints[e,s]=r
        for k,v in r.get('snapshots',{}).items():
            zpath=f/'eval_snapshots'/f'step{int(k):04d}.pt'
            h=v.get('sha256',v.get('file_sha256')) if isinstance(v,dict) else v
            assert h
            add(e,zpath,'冻结里程碑',s,kind='snapshot',expected=h,task=fid)
    add(e,hprod/'data/REAL_PV_PHYS_DEVELOPMENT.npz','冻结开发域与归一化跨度',split='Train/Development')
    mark=j(q/'COMPLETE.json')['files']
    add(e,q/'METRICS.csv','正式指标',expected=mark['METRICS.csv'])
    mt=pd.read_csv(q/'METRICS.csv')
    for domain in domains:
        n=domain+'_POINTWISE.csv';add(e,q/n,'逐点真值与 Phys/Raw 预测',split=domain,expected=mark[n])
        table=pd.read_csv(q/n,float_precision='round_trip').query('method in @methods')
        assert set(table.seed)=={42,3407}
        assert table.date.max()<'2022-12-01'
        assert not table.duplicated(['method','seed','target','target_time']).any()
        assert (pd.to_datetime(table.target_time)-pd.to_datetime(table.issue_time)).dt.total_seconds().div(60).eq(table.lead_minutes).all()
        assert table.groupby(['target','target_time']).truth.nunique().eq(1).all()
        assert table.groupby(['method','seed','target','date']).size().eq(96).all()
        for (method,s),a in table.groupby(['method','seed']):
            stats=[]
            for t,k in zip(targets,span):
                tr=a[a.target==t]; err=tr.phys-tr.truth
                mae=abs(err).mean(); rmse=np.sqrt(np.mean(err**2)); span_mae=mae/k; stats.append(span_mae)
                old=mt.query("method==@method and seed==@s and target==@t and domain==@domain and view=='phys' and group=='all'").iloc[0]
                np.testing.assert_allclose([mae,rmse,span_mae],[old.mae,old.rmse,old.normalized_mae],atol=1e-8,rtol=0)
                def diag(x):
                    x=x.sort_values(['date','lead_minutes']); de=(x.phys-x.truth).to_numpy()
                    delta=x.groupby('date').phys.diff()-x.groupby('date').truth.diff()
                    return dict(n=len(x),MAE=abs(de).mean(),RMSE=np.sqrt(np.mean(de**2)),R2=1-sum(de**2)/sum((x.truth-x.truth.mean())**2),ramp_MAE=abs(delta).mean(),ramp_RMSE=np.sqrt(np.mean(delta**2)))
                results.append(dict(experiment=e,method=method,seed=s,domain=domain,target=t,**diag(tr)))
                if domain=='Cold-Val':
                    for day,x in tr.groupby('date'):daily.append(dict(experiment=e,method=method,seed=s,target=t,date=day,**diag(x)))
            actual=np.mean(stats)
            old=mt.query("method==@method and seed==@s and target=='joint' and domain==@domain and view=='phys' and group=='all'").iloc[0]
            np.testing.assert_allclose(actual,old.normalized_mae,atol=1e-10,rtol=0)
            joint.append(dict(experiment=e,method=method,seed=s,domain=domain,joint_nMAE=actual))
    if e in ['H2','H3']:
        for f in ['GATE_SATURATION.csv','GATE_HOURLY_VARIATION.csv','HOURLY_MECHANISMS.csv','MECHANISM_DISTRIBUTIONS.csv','PATH_ABLATIONS.csv']:
            add(e,q/f,'正式机制诊断',expected=mark.get(f))
for s in (42,3407):
    assert checkpoints['O4',s]['binding']['teacher']['metadata']['anchor_sha256']==checkpoints['A3',s]['checkpoint_sha256']
    hassets=j(hprod/'H_ASSET_REGISTER.json')['assets']
    assert hassets['O4']['anchors'][str(s)]['sha256']==checkpoints['O4',s]['checkpoint_sha256']
    t=hassets['teachers'][str(s)]
    for k in ('H2','H3'):
        assert checkpoints[k,s]['binding']['teacher']==t['content_sha256']
        add(k,hprod/'audit'/t['file'],'O4 教师缓存',s,expected=t['sha256'])
        add(k,hprod/'audit'/t['manifest'],'O4 教师缓存身份',s,expected=t['manifest_sha256'])
a0=B/'CHIFENG_H96_COLD_STATE_R1_FORMAL_S1'
pre=j(B/(CA+'_PRODUCTION_READY_R2')/'REAL_PREFLIGHT.json')['A0']['models']
for s in (42,3407):
    q=a0/f'S1-REF-S{s}'
    r=j(q/'COMPLETE.json')
    assert r==pre[str(s)]['receipt']
    add('A3',q/'COMPLETE.json','A0 基线正式收据',s,task=f'S1-REF-S{s}')
    add('A3',q/'checkpoint.pt','A0 基线权重',s,kind='reference',expected=r['checkpoint_sha256'],task=f'S1-REF-S{s}')
po=B/(PP+'_FORMAL')
for name,z in j(po/'research_review/COMPLETE.json')['binding']['snapshots'].items():
    if name.startswith('O4-'):
        seed=int(name.split('-S')[1].split(':')[0])
        add('O4',po/z['path'],'正式里程碑快照',seed,kind='snapshot',expected=z['sha256'],task=name.split(':')[0])
csv('target_metrics.csv',results);csv('cold_daily_metrics_LOCAL_ONLY.csv',daily);csv('joint_metrics.csv',joint)
diag=B/'GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122'; arc=diag.with_suffix('.zip'); checks=diag/'07_REPRODUCIBILITY/SHA256SUMS.txt'
with zipfile.ZipFile(arc) as z:
    assert z.testzip() is None
    for line in checks.read_text().splitlines():
        h,n=line.split('  ',1); assert h==sha(z.read(diag.name+'/'+n))==digest(diag/n)
add('DIAG',arc,'完整历史诊断 ZIP (CRC/逐文件 SHA256)')
for n in ['03_GENERATION_QUALITY/generation_input.npz','07_REPRODUCIBILITY/source_manifest.json','08_RESEARCH_REVIEW/comprehensive_diagnostic_report.md','06_CROSS_ANALYSIS/augmentation_pairwise.csv','04_P1_FORECAST_DIAGNOSTIC/P1_diagnostic_figures/forecast.png','05_P2_H96_DIAGNOSTIC/P2_diagnostic_figures/forecast.png','03_GENERATION_QUALITY/generation_diagnostic_figures/weather_response.png']:
    add('DIAG',diag/n,'原始诊断子集、复算或展示源图')
for f,a in [('A3_continuous_forecast.png','04_P1_FORECAST_DIAGNOSTIC/P1_diagnostic_figures/forecast.png'),('O4_H2_H3_continuous_forecast.png','05_P2_H96_DIAGNOSTIC/P2_diagnostic_figures/forecast.png')]:
    shutil.copyfile(diag/a,O/f)
wc=B/'WEATHER_CONDITIONED_SOURCE_LOAD_DIFFUSION_RESUMABLE_20261110/formal_output/W8_3407'
rc=j(wc/'train_cold_COMPLETE.json');tr=j(wc/'TRAIN_COMPLETE.json')
for f,h in (rc['files']|tr['files']).items():add('WCSL',wc/f,'正式生成/训练产物',3407,'Train Cold','best' if f=='best.pt' else '',h)
for p in [wc/'TRAIN_COMPLETE.json',wc/'train_cold_COMPLETE.json',wc.parents[1]/'run.py', B/'WCSL_EIGHT_ARM_QUALITY_EVALUATION_20261111/RAW_ORDINARY_VAL_KEY_METRICS.csv', B/'WCSL_M0_M1_EIGHT_ARM_QUALITY_ANALYSIS_20261111.zip']:
    add('WCSL',p,'生成实现、收据或跨模型质量比较',3407 if p.parent==wc else '')
with np.load(wc/'train_cold.npz',allow_pickle=False) as a,np.load(diag/'03_GENERATION_QUALITY/generation_input.npz',allow_pickle=False) as g:
    np.testing.assert_array_equal(a['raw'],g['raw'])
    x=g['raw']; y=g['truth'];jumps=abs(x[:,:,0]-g['prev'][:,None,:]); n=g['night']
    assert x.shape==(9,4,96,3) and (jumps[...,0]>g['train_jump'][:,0].max()).sum()==24
    assert ((x[...,1]<0)&~n[:,None,:]).sum()==103
    np.testing.assert_array_equal(a['weather'],g['weather'])
    ystat=dict(wind_above_empirical_jump=int((jumps[...,0]>g['train_jump'][:,0].max()).sum()),pv_night_nonzero=int(((x[...,1]!=0)&n[:,None,:]).sum()),pv_outside_night_negative=int(((x[...,1]<0)&~n[:,None,:]).sum()),
      load_means=[float(v[...,2].mean()) for v in [x,y]],load_sds=[float(v[...,2].std()) for v in [x,y]],load_ramp_p95=[float(np.quantile(abs(np.diff(v[...,2],axis=-1)),.95)) for v in [x,y]])
gen=B/'CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_FORMAL_V2';q=next(gen.glob('*REVIEW'))
for p in [gen/'COMPLETE.json',gen/'RUN_IDENTITY.json',q/'RESEARCH_COMPLETE.json',q/'METRICS.csv',q/'Cold-Val_POINTWISE.csv',q/'Ordinary Val_POINTWISE.csv']:
    add('AUG',p,'独立增强研究正式身份、逐点及对照')
for f in j(gen/'COMPLETE.json')['fits']:
    p=gen/f
    if (p/'COMPLETE.json').is_file():
        r=j(p/'COMPLETE.json')
        add('AUG',p/'COMPLETE.json','增强模型完成收据',task=f)
        add('AUG',p/'checkpoint.pt','增强模型最终检查点',kind='final',expected=r.get('checkpoint_sha256'),task=f)
for f in ('ABC_12_ARM_COMPARISON.csv','ABC_TRAINING_SUMMARY.csv','RUN_PROVENANCE.json','INTEGRITY_REPORT.json'):
    add('ESDF',B.parent.parent/'CHIFENG_ESDF_ABC_FORMAL_RESULTS_20261108'/f,'早期 H=1 工程历史结果',status='PARTIAL')
csv('ECF_HISTORICAL_ASSET_INVENTORY_LOCAL_ONLY.csv',rows)
summary=pd.DataFrame(rows).groupby('experiment_id').size().to_dict()
(O/'verification.json').write_text(json.dumps(dict(asset_counts=summary,gen_checks=ystat,span=span.tolist(),pointwise_targets=len(results),daily_targets=len(daily)),indent=2),encoding='utf8')
print(summary)
