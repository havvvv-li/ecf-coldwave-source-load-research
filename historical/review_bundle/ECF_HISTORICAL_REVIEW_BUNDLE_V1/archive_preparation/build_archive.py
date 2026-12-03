from pathlib import Path
import json,hashlib,gzip,shutil,csv,io,re,zipfile,sys
import numpy as np,pandas as pd
REPO=Path(__file__).resolve().parents[2]
RUNS=REPO/'runs'
H=REPO/'historical'
ROOT=H/'review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
ROOT.mkdir(parents=True,exist_ok=True)
TASK='ECF-HISTORICAL-REVIEW-ASSET-COMPLETE-ARCHIVE-V2-20261203'
records=[];by_path={};by_hash={};checkpoint_rows=[];partition_rows=[];checks=[]
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def canon(x):return sha_bytes(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def write(p,s):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8')
def csvout(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(d).to_csv(p,index=False,encoding='utf8',lineterminator='\n')
def add(p,group,role,expected=None):
    p=Path(p)
    if not p.is_file():raise FileNotFoundError(p)
    if p in by_path:
        row=by_path[p]
        assert expected is None or row['sha256']==expected,(p,expected)
        if group not in row['experiment_groups'].split('|'):row['experiment_groups']+='|'+group
        return row['source_asset_id']
    digest=sha(p)
    if expected:assert digest==expected,(p,digest,expected)
    if p.is_relative_to(REPO):locator=p.relative_to(REPO).as_posix()
    else:locator='../'+p.relative_to(REPO.parent).as_posix()
    if digest in by_hash:
        dest,encoding=by_hash[digest]
    else:
        compress=p.stat().st_size>8*1024**2 and p.suffix in ('.csv','.json','.log')
        dest=H/'assets'/digest[:2]/(digest+p.suffix+('.gz' if compress else ''))
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            if compress:
                with p.open('rb') as src,dest.open('wb') as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as out:shutil.copyfileobj(src,out)
            else:shutil.copyfile(p,dest)
        encoding='gzip' if compress else 'identity'
        if compress:
            with gzip.open(dest,'rb') as f:h=hashlib.sha256();[h.update(c) for c in iter(lambda:f.read(1048576),b'')];assert h.hexdigest()==digest
        else:assert sha(dest)==digest
        by_hash[digest]=(dest,encoding)
    row=dict(source_asset_id=f'S{len(records)+1:05d}',experiment_groups=group,original_locator=locator,original_filename=p.name,
             original_bytes=p.stat().st_size,sha256=digest,archive_path=dest.relative_to(REPO).as_posix(),encoding=encoding,
             archive_bytes=dest.stat().st_size,archive_sha256=sha(dest),role=role,receipt_hash_verified=bool(expected))
    records.append(row);by_path[p]=row
    return row['source_asset_id']
old=pd.read_csv(RUNS/'ECF_HISTORICAL_ASSET_RECOVERY_20261203/ECF_HISTORICAL_ASSET_INVENTORY_LOCAL_ONLY.csv').fillna('')
# V1 core assets are individually reread. ESDF is recorded as lineage, without importing its raw experiment outputs.
for r in old.itertuples():
    if r.experiment_id=='ESDF':continue
    add(Path(r.original_path),r.experiment_id,'V1 '+r.scientific_value,r.sha256)
print('V1 sources verified',len(records),flush=True)
def source_tree(prod,group):
    for p in sorted((prod/'src').glob('*.py')):add(p,group,'frozen original production source')
    for p in sorted(prod.iterdir()):
        if p.is_file() and p.suffix in ('.md','.json','.csv','.patch') and p.name not in ['SHA256SUMS.txt']:
            add(p,group,'frozen original configuration / protocol / evidence')
CA=RUNS/'CHIFENG_H96_COLD_AWARE_TRAINING_R2_FORMAL'
OP=RUNS/'CHIFENG_H96_POPT_FORMAL'
HH=RUNS/'CHIFENG_H96_H_DUALPATH_FORMAL_R1'
AG=RUNS/'CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_FORMAL_V2'
prods={
'A3':RUNS/'CHIFENG_H96_COLD_AWARE_TRAINING_PRODUCTION_READY_R2',
'O4':RUNS/'CHIFENG_H96_POPT_PRODUCTION_READY',
'H2_H3':RUNS/'CHIFENG_H96_H_DUALPATH_PRODUCTION_READY_R1',
'AUG':RUNS/'CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_PRODUCTION_READY_V2'}
for group,prod in prods.items():source_tree(prod,group)
for group,prod in prods.items():
    for sub in ('data','wcsl'):
        if (prod/sub).is_dir():
            for p in sorted((prod/sub).iterdir()):
                if p.is_file() and p.suffix in ('.npz','.json'):add(p,group,'frozen development data / scaler / generation conditions')
# Validate legal timestamps before archiving selected development arrays.
hp=prods['H2_H3']
with np.load(hp/'data/REAL_PV_PHYS_DEVELOPMENT.npz',allow_pickle=False) as z:
    assert z['time'].max()<np.datetime64('2022-12-01')
    train=z['values'].reshape(-1,96,17)[:263,:,:3]
    spans=np.ptp(train,axis=(0,1)); ramps=np.quantile(abs(np.diff(train,axis=1)),.90,axis=(0,1))
with np.load(hp/'data/CHIFENG_TRAIN_ORDINARY_VAL_NATIVE.npz',allow_pickle=False) as z:
    assert z['dates'].astype('datetime64[D]').max()<np.datetime64('2022-12-01')
def fit(group,formal,method,seed,checkpoint_path=None):
    p=formal/(method+'-S'+str(seed))
    if not p.exists():p=formal/('H96-'+method+'-S'+str(seed))
    rec=read(p/'COMPLETE.json')
    assert rec['step']==2000,(p,rec.get('step'))
    rid=add(p/'COMPLETE.json',group,'fit completion receipt')
    ck=p/'checkpoint.pt'
    cid=add(ck,group,'final checkpoint including optimizer / RNG / trace',rec['checkpoint_sha256'])
    checkpoint_rows.append(dict(experiment=group,method=method,seed=seed,formal_step=rec['step'],cumulative_step=rec.get('cumulative_step',rec['step']),checkpoint_source_asset_id=cid,receipt_source_asset_id=rid,sha256=rec['checkpoint_sha256'],plan_sha256=rec.get('binding',{}).get('plan',''),receipt_path=records[int(rid[1:])-1]['archive_path']))
    return rec
for method in ['A3']:
    for seed in [42,3407]:fit('A3',CA,method,seed)
for seed in [42,3407]:fit('A3',RUNS/'CHIFENG_H96_COLD_STATE_R1_FORMAL_S1','S1-REF',seed)
for seed in [42,3407]:fit('O4',OP,'O4',seed)
for method in ['H1','H2','H3-Static','H3-Dynamic','H4']:
    for seed in [42,3407]:fit('H2_H3',HH,method,seed)
for method in ['F0','F1','F2','W0','W1','W2']:
    for seed in [42,3407]:fit('AUG',AG,method,seed)
# Original formal tables and complete logs are byte-preserved, including original table members outside the standardized method selection.
reviews={g:(p/'research_review' if (p/'research_review').is_dir() else next(p.glob('*REVIEW'))) for g,p in [('A3',CA),('O4',OP),('H2_H3',HH),('AUG',AG)]}
for group,q in reviews.items():
    for p in sorted(q.iterdir()):
        if p.is_file() and p.suffix in ('.csv','.json','.md','.txt'):
            add(p,group,'formal original evaluation / trace / mechanism table')
    formal=q.parent
    receipt=read(formal/'COMPLETE.json')
    identity=read(formal/'RUN_IDENTITY.json');plan=identity.get('plan',identity)
    assert receipt['status']=='COMPLETE' and canon(plan)==receipt['plan_sha256']
    for p in [formal/'COMPLETE.json',formal/'RUN_IDENTITY.json']:add(p,group,'formal identity')
    print(group,'sources',len(records),flush=True)
# P-Opt process traces are in checkpoint and TRAINING_MECHANISM; H per-step traces are also separate JSON.
for n in ['TEACHER_S42.json','TEACHER_S3407.json','TEACHER_S42.npy','TEACHER_S3407.npy','SAMPLER_S42.npy','SAMPLER_S3407.npy']:
    p=hp/'audit'/n
    if p.exists():add(p,'H2_H3','frozen teacher / sampling schedule')
for p in sorted((OP/'teacher_cache').glob('*')):
    if p.is_file():add(p,'O4','teacher source and cache')
for p in sorted((hp/'audit').glob('*.json')):
    if 'TEACHER' in p.name or 'REAL' in p.name:add(p,'H2_H3','read-only production acceptance identity')
# WCSL originals and generation source.
wc=RUNS/'WEATHER_CONDITIONED_SOURCE_LOAD_DIFFUSION_RESUMABLE_20261110/formal_output/W8_3407'
for name in ['best.pt','train_state.pt','history.json','TRAIN_COMPLETE.json','train_cold.npz','train_cold_COMPLETE.json','train_cold_quality.json','train_cold_streams.json']:
    add(wc/name,'WCSL','M0-W8/3407 fixed pool and generator training state')
for p in sorted(wc.parents[1].glob('*.py')):add(p,'WCSL','generator original code')
for name in ['RUN_IDENTITY.json','MODEL_AND_CONDITIONING_SPEC.md','CONFIG.json']:
    p=wc.parents[1]/name
    if p.is_file():add(p,'WCSL','generator frozen identity')
# Do not relabel source M0-W8 as MS-CGDM. Preserve the project's literature comparison only.
for p in [REPO/'src/chifeng_esdf/LU_REPRODUCTION_AND_ADAPTATION_MATRIX.md',REPO/'src/chifeng_esdf/DECISION_AND_BLOCKER_REGISTER.md']:
    add(p,'MS-CGDM','literature and implementation comparison; no author reproduction asset located')
# Preserve immutable historical zip, plus complete expanded diagnosis including numerical and graphical sources.
diag=RUNS/'GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122'
with zipfile.ZipFile(diag.with_suffix('.zip')) as z:
    assert z.testzip() is None
    for line in (diag/'07_REPRODUCIBILITY/SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1);assert sha_bytes(z.read(diag.name+'/'+n))==h==sha(diag/n)
for p in sorted(diag.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts:add(p,'DIAG','2026-11-22 complete historical diagnosis')
add(diag.with_suffix('.zip'),'DIAG','immutable original historical ZIP')
print('all original assets',len(records),'unique',len(by_hash),flush=True)
# Standardization changes column names only. All float columns are parsed with round_trip and serialized round-trip.
columns=['experiment','method','seed','domain','target','timestamp','date','lead','y_true','y_pred_raw','y_pred_phys','valid_mask','source_asset_id']
domains=['Cold-Val','Ordinary Val']; targets=['wind','pv','load']; span_map=dict(zip(targets,spans))
sets={'A3':['A0','A3'],'O4':['A3','O4'],'H2_H3':['O4','H1','H2','H3-Static','H3-Dynamic','H4'],'AUG':['F0','F1','F2','W0','W1','W2']}
standard=[];formal_metrics=[]
for group,q in reviews.items():
    fm=pd.read_csv(q/'METRICS.csv',float_precision='round_trip')
    fm=fm.query("method in @sets[@group]") if False else fm[fm.method.isin(sets[group])]
    fm=fm[fm.domain.isin(domains)]
    fm.insert(0,'experiment',group);formal_metrics.append(fm)
    mark=read(q/('RESEARCH_COMPLETE.json' if group=='AUG' else 'COMPLETE.json'))
    for domain in domains:
        p=q/(domain+'_POINTWISE.csv')
        source_id=add(p,group,'complete original pointwise table')
        files=mark.get('files',{})
        if p.name in files:assert sha(p)==files[p.name]
        x=pd.read_csv(p,float_precision='round_trip')
        x=x[x.method.isin(sets[group])].copy()
        assert x.seed.isin([42,3407]).all()
        assert x.date.max()<'2022-12-01' and x.groupby(['method','seed','date','target']).size().eq(96).all()
        assert x.groupby(['target','target_time']).truth.nunique().eq(1).all()
        assert not x.duplicated(['method','seed','target','target_time']).any()
        assert (pd.to_datetime(x.target_time)-pd.to_datetime(x.issue_time)).dt.total_seconds().div(60).eq(x.lead_minutes).all()
        assert x[['truth','raw','phys']].apply(np.isfinite).all().all()
        x=x.rename(columns=dict(target_time='timestamp',lead_minutes='lead',truth='y_true',raw='y_pred_raw',phys='y_pred_phys'))
        x['experiment']=group;x['source_asset_id']=source_id;x['valid_mask']=1
        x=x[columns].sort_values(['method','seed','target','timestamp'])
        for seed in [42,3407]:
            df=x[x.seed==seed]
            path=ROOT/'pointwise'/f'{group}_{domain.replace(" ","_")}_S{seed}.csv'
            csvout(path,df);partition_rows.append(dict(path=path.relative_to(ROOT).as_posix(),experiment=group,domain=domain,seed=seed,rows=len(df),sha256=sha(path)))
        standard.append(x)
        print(group,domain,'standardized',len(x),flush=True)
allpoints=pd.concat(standard,ignore_index=True)
# Keep the requested single CSV when below GitHub's per-file limit; also expose small domain/seed tables.
full=ROOT/'POINTWISE_PREDICTIONS.csv';csvout(full,allpoints)
if full.stat().st_size>=95*1024**2:
    with full.open('rb') as s,(ROOT/'POINTWISE_PREDICTIONS.csv.gz').open('wb') as o,gzip.GzipFile(fileobj=o,mode='wb',mtime=0,filename='') as z:shutil.copyfileobj(s,z)
    full.unlink() # This is a new derivative, not an original asset.
    full=ROOT/'POINTWISE_PREDICTIONS.csv.gz'
aug=allpoints[allpoints.experiment=='AUG'].copy()
aug['augmentation_type']=aug.method.str[-1].map({'0':'Natural','1':'Repeat','2':'Synthetic'})
aug['supplement_path']=aug.method.str[0].map({'F':'full_weather_history','W':'weather_auxiliary'})
csvout(ROOT/'AUGMENTATION_PREDICTIONS.csv',aug)
csvout(ROOT/'POINTWISE_PARTITIONS.csv',partition_rows)
csvout(ROOT/'FORMAL_TARGET_AND_JOINT_METRICS.csv',pd.concat(formal_metrics,ignore_index=True))
# Derived error metrics use Phys outputs, skip differences at day boundaries.
def metric(a):
    e=a.y_pred_phys-a.y_true; residual=e.to_numpy()
    ramp=a.groupby('date',sort=False).y_pred_phys.diff()-a.groupby('date',sort=False).y_true.diff()
    den=np.sum((a.y_true-a.y_true.mean())**2)
    return dict(n=len(a),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(residual**2)),Bias=e.mean(),R2=1-np.sum(residual**2)/den if den else np.nan,
                Ramp_MAE=abs(ramp).mean(),Ramp_RMSE=np.sqrt(np.mean(ramp.dropna().to_numpy()**2)),n_ramp=ramp.notna().sum())
target_rows=[];day_rows=[]
for keys,a in allpoints.groupby(['experiment','method','seed','domain','target'],sort=False):
    a=a.sort_values(['date','lead'])
    meta=dict(zip(['experiment','method','seed','domain','target'],keys))
    values=metric(a)
    target_rows.append(dict(**meta,**values,normalization_span=span_map[keys[-1]],source_asset_id=a.source_asset_id.iat[0]))
    for date,b in a.groupby('date',sort=False):day_rows.append(dict(**meta,date=date,**metric(b),energy_error_native_unit_h=.25*(b.y_pred_phys-b.y_true).sum(),source_asset_id=a.source_asset_id.iat[0]))
target=pd.DataFrame(target_rows);daily=pd.DataFrame(day_rows)
joint=target.assign(normalized_MAE=target.MAE/target.normalization_span).groupby(['experiment','method','seed','domain']).agg(joint_nMAE=('normalized_MAE','mean'),n_target_values=('n','sum')).reset_index()
joint['seed_aggregation']='individual'
mean=joint.groupby(['experiment','method','domain']).agg(joint_nMAE=('joint_nMAE','mean'),n_target_values=('n_target_values','first')).reset_index()
mean['seed']='mean_42_3407';mean['seed_aggregation']='arithmetic_mean_of_metrics'
joint=pd.concat([joint,mean],ignore_index=True)
csvout(ROOT/'TARGET_METRICS.csv',target);csvout(ROOT/'DAILY_METRICS.csv',daily);csvout(ROOT/'JOINT_METRICS.csv',joint)
# Verify independently recomputed aggregate values against the recorded final official metrics.
fm=pd.concat(formal_metrics,ignore_index=True)
official=fm.query("view=='phys' and group=='all'").copy()
for row in target.itertuples():
    old=official[(official.experiment==row.experiment)&(official.method==row.method)&(official.seed==row.seed)&(official.domain==row.domain)&(official.target==row.target)].iloc[0]
    np.testing.assert_allclose([row.MAE,row.RMSE,row.Bias,row.MAE/row.normalization_span],[old.mae,old.rmse,old.bias,old.normalized_mae],atol=1e-8,rtol=0)
for row in joint[joint.seed_aggregation.eq('individual')].itertuples():
    old=official[(official.experiment==row.experiment)&(official.method==row.method)&(official.seed==row.seed)&(official.domain==row.domain)&(official.target=='joint')].iloc[0]
    np.testing.assert_allclose(row.joint_nMAE,old.normalized_mae,atol=1e-10,rtol=0)
# Small metadata retain exact frozen normalizers. Full input arrays are independently archived, with no December records.
write(ROOT/'FROZEN_METRIC_PARAMETERS.json',json.dumps(dict(targets=targets,train_power_span=spans.tolist(),ramp_threshold_q90=ramps.tolist(),
    train_days_for_statistics=263,forecast_train_target_days=262,seed_ids=[42,3407],domains=domains,forecast_minutes=15,source_asset_id=add(hp/'data/REAL_PV_PHYS_DEVELOPMENT.npz','A3|O4|H2_H3|AUG','frozen legal development data')),indent=2)+'\n')
# Original vs Phys label distinction. Generator Phys labels zero PV at night only; forecast Phys also clips PV negatives.
with np.load(wc/'train_cold.npz',allow_pickle=False) as pool,np.load(diag/'03_GENERATION_QUALITY/generation_input.npz',allow_pickle=False) as d:
    assert pool['raw'].shape==(9,4,96,3) and np.array_equal(pool['raw'],d['raw'])
    power=pool['raw'];night=d['night'].astype(bool)
    phys=power.copy();phys[:,:,:,1]=np.where(night[:,None,:],0,phys[:,:,:,1])
    grow=[]
    for i,date in enumerate(pool['dates'].astype('datetime64[D]')):
        for draw in range(4):
            for slot in range(96):
                t=str(date.astype('datetime64[m]')+np.timedelta64(slot*15,'m'))
                g=power[i,draw,slot];p=phys[i,draw,slot]
                grow.append(dict(generation_id=f'M0-W8-S3407-{str(date)}-D{draw}',weather_background_id=str(date),draw_id=draw,seed=3407,timestamp=t,wind=g[0],pv=g[1],load=g[2],
                    wind_phys=p[0],pv_phys=p[1],load_phys=p[2],mask=int(night[i,slot]),processing_version='frozen_label_phys_night_zero_only',source_asset_id=by_path[wc/'train_cold.npz']['source_asset_id']))
    csvout(ROOT/'WCSL_GENERATED_TRAJECTORIES.csv',grow)
    csvout(ROOT/'WCSL_REAL_COMPARISON.csv',[dict(weather_background_id=str(date),timestamp=str(date.astype('datetime64[m]')+np.timedelta64(slot*15,'m')),wind=d['truth'][i,slot,0],pv=d['truth'][i,slot,1],load=d['truth'][i,slot,2],night=int(night[i,slot])) for i,date in enumerate(pool['dates'].astype('datetime64[D]')) for slot in range(96)])
    np.savez_compressed(ROOT/'WCSL_LABEL_PHYS_AND_MASK.npz',dates=pool['dates'],draw=pool['draw'],phys=phys,night=night,weather=pool['weather'])
    wnames=['temperature','humidity','pressure','precipitation','surface_wind','direction_sin','direction_cos','diffuse_irradiance']
    csvout(ROOT/'WCSL_WEATHER_CONDITIONS.csv',[dict(weather_background_id=str(date),timestamp=str(date.astype('datetime64[m]')+np.timedelta64(hour*60,'m')),**dict(zip(wnames,pool['weather'][i,hour]))) for i,date in enumerate(pool['dates'].astype('datetime64[D]')) for hour in range(24)])
# Narrow experiment entry indexes. Identical source bytes are stored only once in historical/assets.
for group,folder in [('A3',H/'experiments/A3'),('O4',H/'experiments/O4'),('H2_H3',H/'experiments/H2_H3'),('WCSL',H/'diffusion/WCSL_M0_W8_SEED3407'),('DIAG',H/'diffusion/GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122'),('AUG',H/'augmentation/H96_WEATHER_HISTORY_V2'),('MS-CGDM',H/'diffusion/MS_CGDM_EVIDENCE')]:
    subset=[r for r in records if group in r['experiment_groups'].split('|')]
    csvout(folder/'ASSET_INDEX.csv',subset)
    write(folder/'README.md',f'# {group}\n\n原始资产按 SHA256 去重保存。ASSET_INDEX.csv 中 archive_path 为仓库根相对路径。encoding=gzip 时解压后与原始 SHA256 一致。通过 review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1 查看标准化指标与逐点 CSV。\n')
csvout(ROOT/'SOURCE_ASSET_MANIFEST.csv',records)
csvout(ROOT/'CHECKPOINT_AND_CONFIG_INDEX.csv',checkpoint_rows)
csvout(ROOT/'ORIGINAL_TO_STANDARDIZED.csv',[dict(standardized_path=r['path'],source_asset_id=by_path[reviews[r['experiment']]/(r['domain']+'_POINTWISE.csv')]['source_asset_id'],rows=r['rows']) for r in partition_rows])
# Source receipt hashes and source source-tree equality are checked separately from new derivative identities.
summary=dict(task=TASK,original_source_records=len(records),unique_original_payloads=len(by_hash),original_unique_bytes=sum(p.stat().st_size for p in by_hash.values() for p in []),pointwise_rows=len(allpoints),target_metric_rows=len(target),daily_metric_rows=len(daily),joint_metric_rows=len(joint),
             partition_files=len(partition_rows),generated_trajectories=36,generated_rows=len(grow),final_checkpoints=len(checkpoint_rows),originals_sha256_verified=True,fit_calls=0,forward_calls=0,generation_calls=0,final_test_accesses=0,pointwise_file=full.name)
summary['original_unique_bytes']=sum(r['original_bytes'] for r in {x['sha256']:x for x in records}.values())
summary['archived_original_bytes']=sum(p.stat().st_size for p,_ in by_hash.values())
write(ROOT/'BUILD_VERIFICATION.json',json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
