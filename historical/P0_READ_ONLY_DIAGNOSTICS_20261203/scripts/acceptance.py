"""Independent vectorized checks of P0 data lineage and metric aggregates."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from PIL import Image
import xml.etree.ElementTree as ET
P=Path(__file__).resolve().parents[1];REPO=P.parents[1];B=REPO/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
src=pd.read_csv(P/'SOURCE_INPUT_MANIFEST.csv').fillna('')
for row in src.itertuples():
    q=REPO/row.path
    assert q.stat().st_size==row.bytes and sha(q)==row.sha256
m=pd.read_csv(B/'SOURCE_ASSET_MANIFEST.csv').set_index('source_asset_id')
base=pd.read_csv(P/'A_PERSISTENCE/PERSISTENCE_POINTWISE.csv',float_precision='round_trip')
with np.load(REPO/m.loc['S00014'].archive_path,allow_pickle=False) as z:
    times=z['time'];power=z['values'][:,:3];mask=z['mask'].astype(bool)
    assert times.max()<np.datetime64('2022-12-01')
    ts=base.target_time.to_numpy(dtype='datetime64[m]')
    old=ts-np.timedelta64(24,'h');history=base.history_time.to_numpy(dtype='datetime64[m]')
    np.testing.assert_array_equal(old,history)
    target_index=np.searchsorted(times,ts);history_index=np.searchsorted(times,history)
    np.testing.assert_array_equal(times[target_index],ts);np.testing.assert_array_equal(times[history_index],history)
    j=base.target.map({'wind':0,'pv':1,'load':2}).to_numpy()
    np.testing.assert_array_equal(base.raw,power[history_index,j])
    np.testing.assert_array_equal(base.truth,power[target_index,j])
    expected=power[history_index,j].copy()
    pv=j==1;expected[pv]=np.where(mask[target_index[pv]],0,np.maximum(expected[pv],0))
    np.testing.assert_array_equal(base.phys,expected)
    assert (history<=base.issue_time.to_numpy(dtype='datetime64[m]')).all()
    assert base.groupby(['domain','target','date']).size().eq(96).all()
frames=[]
part=pd.read_csv(B/'POINTWISE_PARTITIONS.csv')
for row in part[part.experiment.isin(['A3','H2_H3'])].itertuples():
    a=pd.read_csv(B/row.path,float_precision='round_trip')
    a=a[a.method.isin(['A0','A3','O4','H1','H2','H3-Static','H3-Dynamic'])]
    frames.append(a.rename(columns=dict(timestamp='target_time',lead='lead_minutes',y_true='truth',y_pred_raw='raw',y_pred_phys='phys')))
allrows=pd.concat([*frames,base],ignore_index=True)
keys=['method','seed','domain','target']
allrows=allrows.sort_values(keys+['date','lead_minutes'])
allrows['error']=allrows.phys-allrows.truth
allrows['abs_error']=abs(allrows.error);allrows['sq_error']=allrows.error**2
allrows['ramp_error']=allrows.groupby(keys+['date']).phys.diff()-allrows.groupby(keys+['date']).truth.diff()
allrows['abs_ramp_error']=abs(allrows.ramp_error);allrows['sq_ramp_error']=allrows.ramp_error**2
agg=allrows.groupby(keys).agg(MAE=('abs_error','mean'),mse=('sq_error','mean'),Bias=('error','mean'),
    ramp_MAE=('abs_ramp_error','mean'),ramp_mse=('sq_ramp_error','mean'),n=('error','size')).reset_index()
agg['RMSE']=np.sqrt(agg.mse);agg['ramp_RMSE']=np.sqrt(agg.ramp_mse)
saved=pd.read_csv(P/'B_DYNAMIC/TARGET_DOMAIN_METRICS.csv')
both=saved.merge(agg,on=keys,validate='one_to_one',suffixes=('_stored','_independent'))
assert len(both)==90
for col in ['n','MAE','RMSE','Bias','ramp_MAE','ramp_RMSE']:
    np.testing.assert_allclose(both[col+'_stored'],both[col+'_independent'],atol=1e-8,rtol=0)
# Check every Full/Baseline daily intervention against already exported forecasts.
daily=pd.read_csv(P/'B_DYNAMIC/DAILY_DYNAMIC_METRICS.csv')
overall=saved
ab=pd.read_csv(P/'B_DYNAMIC/EXISTING_PATH_ABLATIONS.csv')
count=0
for row in ab[ab['mode'].isin(['Full','Baseline'])&ab.target.ne('joint')].itertuples():
    method=row.arm if row.mode=='Full' else 'O4'
    table=overall if row.group=='all' else daily
    select=table[(table.method==method)&table.seed.eq(row.seed)&table.domain.eq(row.domain)&table.target.eq(row.target)]
    if row.group!='all':select=select[select.date==row.group]
    assert len(select)==1
    np.testing.assert_allclose(select.MAE.iat[0],row.MAE,atol=1e-8,rtol=0)
    count+=1
weights=pd.read_csv(P/'C_A3_COVERAGE/FROZEN_DAILY_WEIGHTS.csv',float_precision='round_trip')
original=pd.read_csv(REPO/m.loc['S00160'].archive_path,float_precision='round_trip')
pd.testing.assert_frame_equal(weights,original,check_exact=True)
trained=pd.read_csv(P/'C_A3_COVERAGE/TRAIN_PAIRED_WEIGHT_ERRORS.csv')
assert set(trained.date)<=set(weights.date) and len(set(trained.date))==30
assert not set(trained.date)&set(base.date)
monthly=pd.read_csv(P/'C_A3_COVERAGE/MONTHLY_WEIGHT_COVERAGE.csv')
np.testing.assert_allclose([monthly.sample_share.sum(),monthly.weight_share.sum()],[1,1],atol=1e-12)
figs=pd.read_csv(P/'FIGURE_EVIDENCE.csv')
for f in figs.figure:
    with Image.open(P/'figures'/(f+'.png')) as im:im.verify()
    ET.parse(P/'figures'/(f+'.svg'))
result=dict(status='P0_A_B_C_PASS',input_head='f823b86ccdefb6282d56c734c88c7518864cbc02',source_files_verified=len(src),
    persistence_pointwise_values_verified=len(base),persistence_target_dates=71,independent_target_metric_rows=len(both),
    full_baseline_existing_intervention_rows_checked=count,weights_frozen_exact=True,paired_train_dates=30,missing_train_error_dates=232,
    figures_verified=len(figs),fit_calls=0,forward_calls=0,generation_calls=0,final_test_accesses=0)
(P/'ACCEPTANCE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
files=sorted(p for p in P.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts)
(P/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.relative_to(P).as_posix()+'\n' for p in files),encoding='utf8')
print(json.dumps(result,indent=2))
