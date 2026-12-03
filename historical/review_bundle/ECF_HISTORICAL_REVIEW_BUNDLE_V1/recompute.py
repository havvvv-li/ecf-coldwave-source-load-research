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
