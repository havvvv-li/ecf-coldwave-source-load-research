"""P0 read-only diagnostics. Only archived fixed arrays/CSV; no production model imports."""
from pathlib import Path
import json,hashlib,gzip,sys,platform
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
B=REPO/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
MAN=pd.read_csv(B/'SOURCE_ASSET_MANIFEST.csv').set_index('source_asset_id')
used={};sources=[];summaries={}
for d in ['A_PERSISTENCE','B_DYNAMIC','C_A3_COVERAGE','figures']: (ROOT/d).mkdir(exist_ok=True)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def reg(p,role,sid=''):
    p=Path(p)
    if p in used:return
    used[p]=True;sources.append(dict(path=p.relative_to(REPO).as_posix(),bytes=p.stat().st_size,sha256=digest(p),source_asset_id=sid,role=role))
def asset(sid,role):
    row=MAN.loc[sid];p=REPO/row.archive_path
    reg(p,role,sid);assert digest(p)==row.archive_sha256
    h=hashlib.sha256();opener=gzip.open if row.encoding=='gzip' else open
    with opener(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    assert h.hexdigest()==row.sha256
    return p
def table(sid,role):return pd.read_csv(asset(sid,role),float_precision='round_trip')
def csv(p,data):pd.DataFrame(data).to_csv(ROOT/p,index=False,encoding='utf8',lineterminator='\n')
def write(name,value): (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def firstkey(ending,prefix=''):
    hit=MAN[MAN.original_locator.str.endswith(ending)&MAN.original_locator.str.contains(prefix,regex=False)]
    assert len(hit)==1,(ending,prefix,len(hit))
    return hit.index[0]
for n in ['historical/ECF_REVIEW_NEXT_STEPS_V1.0.md','historical/ECF_INDEPENDENT_SCIENTIFIC_REVIEW_V1.0.md',
          'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/SOURCE_ASSET_MANIFEST.csv',
          'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/DATA_DICTIONARY.md']:
    reg(REPO/n,'frozen P0 scope / provenance')
for sid in ['S00248','S00041','S00256','S00039']:
    asset(sid,'read-only metric / intervention / state definitions')
data_sid=firstkey('/src/h96_data.py','CHIFENG_H96_H_DUALPATH_PRODUCTION_READY_R1')
asset(data_sid,'physical input / projection / Train thresholds')
param=B/'FROZEN_METRIC_PARAMETERS.json';reg(param,'frozen Train metric denominators')
par=json.loads(param.read_bytes());targets=['wind','pv','load']
span=dict(zip(targets,par['train_power_span']));ramp_thr=dict(zip(targets,par['ramp_threshold_q90']))
pv_cut=.01*span['pv']
parts_path=B/'POINTWISE_PARTITIONS.csv';reg(parts_path,'pointwise partition index')
parts=pd.read_csv(parts_path)
frames=[]
for row in parts[parts.experiment.isin(['A3','H2_H3'])].itertuples():
    p=B/row.path;reg(p,'existing fixed final-checkpoint forecasts');assert digest(p)==row.sha256
    x=pd.read_csv(p,float_precision='round_trip')
    x=x[x.method.isin(['A0','A3','O4','H1','H2','H3-Static','H3-Dynamic'])]
    x=x.rename(columns={'y_true':'truth','y_pred_raw':'raw','y_pred_phys':'phys','timestamp':'target_time','lead':'lead_minutes'})
    assert x.valid_mask.eq(1).all();frames.append(x)
pred=pd.concat(frames,ignore_index=True)
keys=['method','seed','domain','target','date','target_time']
assert not pred.duplicated(keys).any()
assert pred.groupby(['domain','date','target','target_time']).truth.nunique().eq(1).all()
assert pred.groupby(['method','seed','domain','target','date']).size().eq(96).all()
assert pred.date.max()<'2022-12-01'
assert set(pred.seed)=={42,3407}
dates=np.arange('2022-01-01','2022-12-01',dtype='datetime64[D]')
with np.load(asset('S00014','legal development power, timestamps and frozen solar mask'),allow_pickle=False) as z:
    expected=dates[:,None].astype('datetime64[m]')+np.arange(96)*np.timedelta64(15,'m')
    assert np.array_equal(z['time'].reshape(-1,96),expected)
    assert z['values'].shape==(334*96,17) and np.isfinite(z['values'][:,:3]).all()
    power=z['values'].reshape(334,96,17)[:,:,:3];night=z['mask'].reshape(334,96).astype(bool)
    assert np.all(power[:,:,1][night]==0)
    np.testing.assert_array_equal(np.ptp(power[:263],axis=(0,1)),np.array(list(span.values())))
    np.testing.assert_allclose(np.quantile(abs(np.diff(power[:263],axis=1)),.9,axis=(0,1)),list(ramp_thr.values()),atol=1e-12)
date_index={str(d):i for i,d in enumerate(dates)}
domains={'Ordinary Val':np.arange(263,331),'Cold-Val':np.arange(331,334)}
pr=[];audit=[]
for domain,ids in domains.items():
    for i in ids:
        previous=i-1;issue=expected[i,0]-np.timedelta64(15,'m')
        assert dates[previous]==dates[i]-np.timedelta64(1,'D') and np.all(expected[previous]<=issue)
        assert (expected[i]-expected[previous]==np.timedelta64(1,'D')).all()
        raw=power[previous].copy();phys=raw.copy()
        phys[:,1]=np.where(night[i],0,np.maximum(phys[:,1],0))
        for t,name in enumerate(targets):
            truth=power[i,:,t]
            audit.append(dict(domain=domain,target=name,target_date=str(dates[i]),history_date=str(dates[previous]),issue_time=str(issue),
                history_first=str(expected[previous,0]),history_last=str(expected[previous,-1]),target_points=96,history_points=96,
                missing_points=0,nonfinite=0,history_last_equals_issue=bool(expected[previous,-1]==issue),history_source_asset_id='S00014',status='PASS_zero_latency_assumption'))
            for q in range(96):
                pr.append(dict(experiment='P0-Persistence',method='Persistence',seed=0,domain=domain,target=name,date=str(dates[i]),
                    target_time=str(expected[i,q]),lead_minutes=(q+1)*15,truth=truth[q],raw=raw[q,t],phys=phys[q,t],valid_mask=1,
                    history_time=str(expected[previous,q]),issue_time=str(issue),night=int(night[i,q]),source_asset_id='S00014'))
persist=pd.DataFrame(pr)
csv('A_PERSISTENCE/PERSISTENCE_POINTWISE.csv',persist);csv('A_PERSISTENCE/HISTORY_INPUT_AUDIT.csv',audit)
# Verify model truth and frozen forecast-side Phys rules against the same input array.
for (date,t),a in pred.groupby(['date','target']):
    i=date_index[date];j=targets.index(t)
    for (_,seed),z in a.groupby(['method','seed']):
        z=z.sort_values('lead_minutes')
        np.testing.assert_array_equal(z.truth,power[i,:,j])
        expected_phys=np.where(night[i],0,np.maximum(z.raw,0)) if t=='pv' else z.raw.to_numpy()
        np.testing.assert_allclose(z.phys,expected_phys,atol=1e-9,rtol=0)
models=pd.concat([pred,persist],ignore_index=True)
def corr(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
def basic(a):
    e=a.phys-a.truth; den=((a.truth-a.truth.mean())**2).sum()
    return dict(n=len(a),valid_dates=a.date.nunique(),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),Bias=e.mean(),
                R2=1-np.sum(e**2)/den if den else np.nan,normalized_MAE=abs(e).mean()/span[a.target.iat[0]])
def dynamic(a):
    a=a.sort_values('lead_minutes')
    y=a.truth.to_numpy();p=a.phys.to_numpy();e=p-y;dy=np.diff(y);dp=np.diff(p);de=dp-dy;thr=ramp_thr[a.target.iat[0]]
    isr=abs(dy)>thr;nonzero=dy!=0
    lags=[]
    for lag in range(-8,9):
        yy,pp=(dy[:-lag],dp[lag:]) if lag>0 else ((dy[-lag:],dp[:lag]) if lag<0 else (dy,dp))
        value=corr(yy,pp)
        if np.isfinite(value):lags.append((value,-abs(lag),-lag,lag))
    best=max(lags) if lags else (np.nan,0,0,np.nan)
    return dict(**basic(a),energy_error=.25*e.sum(),energy_abs_error=abs(.25*e.sum()),peak_error=p.max()-y.max(),valley_error=p.min()-y.min(),
        peak_abs_error=abs(p.max()-y.max()),valley_abs_error=abs(p.min()-y.min()),peak_time_error_min=15*(p.argmax()-y.argmax()),
        peak_abs_time_error_min=15*abs(p.argmax()-y.argmax()),valley_time_error_min=15*(p.argmin()-y.argmin()),
        valley_abs_time_error_min=15*abs(p.argmin()-y.argmin()),truth_peak=y.max(),pred_peak=p.max(),
        truth_valley=y.min(),pred_valley=p.min(),truth_sd=y.std(),pred_sd=p.std(),truth_range=np.ptp(y),pred_range=np.ptp(p),
        sd_ratio=p.std()/y.std() if y.std() else np.nan,range_ratio=np.ptp(p)/np.ptp(y) if np.ptp(y) else np.nan,
        ramp_MAE=abs(de).mean(),ramp_RMSE=np.sqrt(np.mean(de**2)),ramp_n=95,
        ramp_level_MAE=abs(e[1:])[isr].mean() if isr.any() else np.nan,non_ramp_level_MAE=abs(e[1:])[~isr].mean() if (~isr).any() else np.nan,
        ramp_event_n=int(isr.sum()),direction_n=int(nonzero.sum()),direction_correct=int((np.sign(dy[nonzero])==np.sign(dp[nonzero])).sum()),
        ramp_direction_correct=int((np.sign(dy[isr])==np.sign(dp[isr])).sum()),
        residual_sd=e.std(),residual_acf1=corr(e[:-1],e[1:]),residual_acf4=corr(e[:-4],e[4:]),
        truth_delta_sd=dy.std(),pred_delta_sd=dp.std(),delta_sd_ratio=dp.std()/dy.std() if dy.std() else np.nan,
        delta_correlation=corr(dy,dp),best_delta_lag_min=15*best[-1],best_delta_correlation=best[0],
        max_up_timing_error_min=15*(dp.argmax()-dy.argmax()),max_down_timing_error_min=15*(dp.argmin()-dy.argmin()),
        max_up_amplitude_error=dp.max()-dy.max(),max_down_amplitude_error=dp.min()-dy.min())
group=['method','seed','domain','target']
daily=[];segments=[];lead=[]
for keys,a in models.groupby(group,sort=False):
    meta=dict(zip(group,keys))
    for date,b in a.groupby('date',sort=False):daily.append(dict(**meta,date=date,**dynamic(b)))
    for segment,b in a.groupby((a.lead_minutes-1)//360):
        index=int(segment);segments.append(dict(**meta,segment=['00-06h','06-12h','12-18h','18-24h'][index],first_point=1+24*index,last_point=24*(index+1),
            lead_minutes_first=15+360*index,lead_minutes_last=360*(index+1),**basic(b)))
    for minute,b in a.groupby('lead_minutes'):lead.append(dict(**meta,lead_minutes=int(minute),**basic(b)))
daily=pd.DataFrame(daily);segment=pd.DataFrame(segments)
overall=[]
for keys,a in models.groupby(group,sort=False):
    meta=dict(zip(group,keys));d=daily[np.logical_and.reduce([daily[k].eq(v) for k,v in meta.items()])]
    day_summary=d[['peak_abs_error','valley_abs_error','peak_abs_time_error_min','valley_abs_time_error_min','energy_abs_error','sd_ratio','range_ratio','delta_sd_ratio']].mean().to_dict()
    ramp_n=d.ramp_event_n.sum();nonramp_n=(d.ramp_n-d.ramp_event_n).sum()
    ramp_level=np.nansum(d.ramp_level_MAE*d.ramp_event_n)/ramp_n if ramp_n else np.nan
    nonramp=np.nansum(d.non_ramp_level_MAE*(d.ramp_n-d.ramp_event_n))/nonramp_n if nonramp_n else np.nan
    overall.append(dict(**meta,**basic(a),**day_summary,ramp_MAE=d.ramp_MAE.mean(),ramp_RMSE=np.sqrt(np.mean(d.ramp_RMSE**2)),
        ramp_n=d.ramp_n.sum(),ramp_events=ramp_n,ramp_level_MAE=ramp_level,non_ramp_level_MAE=nonramp,
        direction_agreement=d.direction_correct.sum()/d.direction_n.sum() if d.direction_n.sum() else np.nan,
        ramp_direction_agreement=d.ramp_direction_correct.sum()/ramp_n if ramp_n else np.nan))
overall=pd.DataFrame(overall)
joint=overall.groupby(['method','seed','domain']).agg(joint_nMAE=('normalized_MAE','mean'),valid_dates=('valid_dates','first'),n_target_values=('n','sum')).reset_index()
csv('B_DYNAMIC/TARGET_DOMAIN_METRICS.csv',overall);csv('B_DYNAMIC/DAILY_DYNAMIC_METRICS.csv',daily)
csv('B_DYNAMIC/LEAD_SEGMENT_METRICS.csv',segments);csv('B_DYNAMIC/LEAD_POINT_METRICS.csv',lead)
csv('B_DYNAMIC/JOINT_METRICS.csv',joint)
csv('A_PERSISTENCE/PERSISTENCE_METRICS.csv',overall.query("method=='Persistence'"))
# Include original PV effective daylight convention for all methods.
pve=[]
for keys,a in models.query("target=='pv'").groupby(['method','seed','domain']):
    ix=a.date.map(date_index).to_numpy();slot=(a.lead_minutes.to_numpy()//15)-1
    keep=(~night[ix,slot]) & (a.truth.to_numpy()>pv_cut)
    pve.append(dict(zip(['method','seed','domain'],keys))|dict(target='pv',effective_threshold=pv_cut,**basic(a[keep])))
csv('B_DYNAMIC/PV_EFFECTIVE_DAYLIGHT.csv',pve)
contrasts=[('A3','A0'),('O4','A3'),('H1','O4'),('H2','H1'),('H3-Dynamic','H3-Static'),('H2','O4'),('H3-Dynamic','H2'),('H3-Dynamic','O4')]
def paired(df,keys,fields):
    rows=[];idx=df.set_index(['method','seed']+keys)
    for a,b in contrasts:
        for key,ra in df[df.method==a].set_index(['seed']+keys).iterrows():
            key=key if isinstance(key,tuple) else (key,)
            rb=idx.loc[(b,*key)]
            rec=dict(contrast=a+' vs '+b,candidate=a,baseline=b,**dict(zip(['seed']+keys,key)))
            for f in fields:
                rec[f+'_delta']=ra[f]-rb[f]
                rec[f+'_change_percent']=100*(ra[f]/rb[f]-1) if np.isfinite(rb[f]) and rb[f]!=0 else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)
comp=paired(overall,['domain','target'],['MAE','RMSE','ramp_MAE','ramp_RMSE','peak_abs_error','direction_agreement'])
dc=paired(daily,['domain','target','date'],['MAE','RMSE','ramp_MAE','ramp_RMSE','peak_abs_error'])
sc=paired(segment,['domain','target','segment'],['MAE','RMSE'])
csv('B_DYNAMIC/PAIRED_DOMAIN_COMPARISONS.csv',comp);csv('B_DYNAMIC/PAIRED_DAILY_COMPARISONS.csv',dc);csv('B_DYNAMIC/PAIRED_LEAD_COMPARISONS.csv',sc)
ref=overall.query("method=='Persistence'").set_index(['domain','target'])
basecomp=overall[overall.method.isin(['A0','A3'])].copy().join(ref[['MAE','RMSE','ramp_MAE']].add_prefix('Persistence_'),on=['domain','target'])
for f in ['MAE','RMSE','ramp_MAE']:basecomp[f+'_vs_Persistence_percent']=100*(basecomp[f]/basecomp['Persistence_'+f]-1)
csv('A_PERSISTENCE/A0_A3_VS_PERSISTENCE.csv',basecomp)
# Recover original same-checkpoint interventions and gates, without executing their producing functions.
ab=table('S00065','existing same-checkpoint path-intervention error tables')
ab=ab[(ab.domain.isin(domains))&ab.arm.isin(['H2','H3-Static','H3-Dynamic'])&ab.view.eq('phys')].copy()
ab['mode']=ab['mode'].replace({'normalized':'Full','shared_only':'Shared-only','private_only':'Private-only','baseline':'Baseline'})
csv('B_DYNAMIC/EXISTING_PATH_ABLATIONS.csv',ab)
full=ab.query("mode=='Full' and group=='all'")
for row in full.itertuples():
    z=joint[(joint.method==row.arm)&joint.seed.eq(row.seed)&joint.domain.eq(row.domain)]
    if row.target=='joint':np.testing.assert_allclose(row.normalized_MAE,z.joint_nMAE.iat[0],atol=1e-8,rtol=0)
    else:
        z=overall[(overall.method==row.arm)&overall.seed.eq(row.seed)&overall.domain.eq(row.domain)&overall.target.eq(row.target)]
        np.testing.assert_allclose(row.MAE,z.MAE.iat[0],atol=1e-8,rtol=0)
abrows=[]
for (domain,arm,seed,groupname,target),a in ab.groupby(['domain','arm','seed','group','target']):
    a=a.set_index('mode');col='normalized_MAE' if target=='joint' else 'MAE'
    f,s,p,b=[a.loc[k,col] for k in ['Full','Shared-only','Private-only','Baseline']]
    abrows.append(dict(domain=domain,method=arm,seed=seed,group=groupname,target=target,
        Full=f,Shared_only=s,Private_only=p,Baseline=b,full_minus_baseline=f-b,
        shared_increment_at_private=f-p,private_increment_at_shared=f-s,shared_alone_minus_baseline=s-b,
        private_alone_minus_baseline=p-b,interaction=f-s-p+b,
        full_vs_baseline_percent=100*(f/b-1) if b else np.nan,shared_increment_percent=100*(f/p-1) if p else np.nan))
csv('B_DYNAMIC/PATH_ATTRIBUTION.csv',abrows)
hourly=table('S00063','existing hourly gates, sensitivity and frozen T/C/R states')
hourly=hourly[hourly.domain.isin(domains)&hourly.method.isin(['H2','H3-Static','H3-Dynamic'])].copy()
assert hourly.groupby(['domain','method','seed','date','target']).size().eq(24).all()
# Retain all selected observational hours, including the originally exported state and gate interventions.
csv('B_DYNAMIC/EXISTING_GATE_STATE_HOURLY.csv',hourly)
gh=[];relations=[]
for key,a in hourly.groupby(['domain','method','seed','date','target']):
    meta=dict(zip(['domain','method','seed','date','target'],key))
    for gate in ['shared','private']:
        g=a[gate+'_gate']
        gh.append(dict(**meta,path=gate,gate_mean=g.mean(),gate_min=g.min(),gate_max=g.max(),gate_sd=g.std(ddof=1),gate_range=np.ptp(g),
            near_lower_fraction=np.mean(g<=.55),near_upper_fraction=np.mean(g>=1.45),
            near_either_fraction=np.mean(abs(g-1)>=.45),power_delta_abs=a[gate+'_power_delta_abs'].mean(),
            state_sensitivity_abs=a.state_sensitivity_abs.mean(),modulation_delta_abs=a.modulation_delta_abs.mean(),
            T_mean=a['T'].mean(),C_mean=a['C'].mean(),R_mean=a['R'].mean()))
        for state in ['T','C','R']:
            relations.append(dict(**meta,path=gate,state=state,within_day_pearson=corr(a[state],g),state_range=np.ptp(a[state]),gate_range=np.ptp(g)))
csv('B_DYNAMIC/GATE_DAILY_SUMMARY.csv',gh);csv('B_DYNAMIC/GATE_STATE_RELATIONSHIPS.csv',relations)
bins=[]
for state in ['T','C','R']:
    x=hourly[hourly.method.isin(['H3-Static','H3-Dynamic'])].copy()
    x=x[x[state].notna()]
    x['state_bin']=np.select([x[state]<1/3,x[state]<2/3],['[0,1/3)','[1/3,2/3)'],default='[2/3,1]')
    y=x.groupby(['domain','method','seed','target','state_bin']).agg(n=('hour','size'),shared_gate=('shared_gate','mean'),private_gate=('private_gate','mean'),state_sensitivity_abs=('state_sensitivity_abs','mean'),modulation_delta_abs=('modulation_delta_abs','mean')).reset_index()
    y['state']=state;bins.append(y)
csv('B_DYNAMIC/EXISTING_STATE_BIN_SUMMARY.csv',pd.concat(bins,ignore_index=True))
# Exact hourly alignment permits a descriptive association of raw intervention magnitudes and actual errors.
eh=pred.copy();eh['hour']=(eh.lead_minutes-1)//60;eh['abs_error']=abs(eh.phys-eh.truth)
eh=eh.groupby(['method','seed','domain','target','date','hour']).agg(hourly_MAE=('abs_error','mean')).reset_index()
for method in ['H3-Dynamic','H3-Static']:
    candidate=eh[eh.method==method].drop(columns='method')
    base=eh[eh.method=='O4'].drop(columns='method').rename(columns={'hourly_MAE':'O4_hourly_MAE'})
    joined=hourly[hourly.method==method].merge(candidate,on=['seed','domain','target','date','hour'],validate='one_to_one')
    joined=joined.merge(base,on=['seed','domain','target','date','hour'],validate='one_to_one')
    joined['MAE_minus_O4']=joined.hourly_MAE-joined.O4_hourly_MAE
    csv('B_DYNAMIC/'+method+'_GATE_ERROR_ALIGNED.csv',joined)
# C: use frozen values only, and compare only dates with archived Train forecasts.
w=table('S00160','frozen 262-day A3 severity and weight values')
cal=json.loads(asset('S00005','frozen Train-only calibration').read_bytes())
assert len(w)==262 and w.cold.sum()==9 and w.high_non_cold.sum()==21
assert w.date.min()=='2022-01-02' and w.date.max()=='2022-09-20'
assert np.isfinite(w.A3_weight).all() and (w.A3_weight>0).all()
ess=w.A3_weight.sum()**2/np.sum(w.A3_weight**2)
np.testing.assert_allclose(ess/len(w),cal['A3_ESS'],atol=1e-12,rtol=0)
np.testing.assert_allclose(w.loc[w.cold==1,'A3_weight'].sum()/w.A3_weight.sum(),cal['A3_cold_share'],atol=1e-12)
csv('C_A3_COVERAGE/FROZEN_DAILY_WEIGHTS.csv',w)
w['month']=w.date.str[:7]
monthly=w.groupby('month').agg(legal_days=('date','size'),weight_total=('A3_weight','sum'),weight_mean=('A3_weight','mean'),cold_days=('cold','sum'),high_non_cold_days=('high_non_cold','sum')).reset_index()
monthly['sample_share']=monthly.legal_days/len(w);monthly['weight_share']=monthly.weight_total/w.A3_weight.sum()
csv('C_A3_COVERAGE/MONTHLY_WEIGHT_COVERAGE.csv',monthly)
weights=[]
for groupname,mask in [('Cold',w.cold==1),('High severity non-Cold',w.high_non_cold),('Other non-Cold',(w.cold==0)&~w.high_non_cold),('All',np.ones(len(w),bool))]:
    z=w[mask]
    weights.append(dict(group=groupname,n_dates=len(z),weight_sum=z.A3_weight.sum(),weight_share=z.A3_weight.sum()/w.A3_weight.sum(),mean=z.A3_weight.mean(),maximum=z.A3_weight.max()))
csv('C_A3_COVERAGE/WEIGHT_GROUP_SHARES.csv',weights)
quantile=w.A3_weight.quantile([0,.05,.25,.5,.75,.9,.95,.99,1])
csv('C_A3_COVERAGE/WEIGHT_QUANTILES.csv',pd.DataFrame({'quantile':quantile.index,'value':quantile.to_numpy()}))
ordered=w.sort_values(['A3_weight','date'],ascending=[False,True]).copy()
ordered['rank']=np.arange(1,len(w)+1);ordered['cumulative_weight_share']=ordered.A3_weight.cumsum()/w.A3_weight.sum()
csv('C_A3_COVERAGE/WEIGHT_RANKED_DATES.csv',ordered)
exposure=table('S00006','frozen actual A3 exposure/weight audit')
exposure=exposure[exposure.arm=='A3'].copy()
assert exposure.groupby('seed').date.nunique().eq(262).all()
for _,a in exposure.groupby('seed'):
    np.testing.assert_allclose(a.merge(w[['date','A3_weight']],on='date',validate='one_to_one').weight,a.merge(w[['date','A3_weight']],on='date',validate='one_to_one').A3_weight,atol=1e-12)
expo=[]
for seed,a in exposure.merge(w[['date','high_non_cold']],on='date',validate='many_to_one').groupby('seed'):
    for groupname,mask in [('Cold',a.cold==1),('High severity non-Cold',a.high_non_cold),('Other non-Cold',(a.cold==0)&~a.high_non_cold)]:
        z=a[mask];expo.append(dict(seed=seed,group=groupname,windows=z.exposures.sum(),weighted_exposure=z.weighted_exposure.sum(),weighted_exposure_share=z.weighted_exposure.sum()/a.weighted_exposure.sum()))
csv('C_A3_COVERAGE/ACTUAL_TRAIN_EXPOSURE_SHARES.csv',expo)
train=[]
for ending,domain in [('Train Cold_POINTWISE.csv','Train Cold'),('Train high noncold_POINTWISE.csv','Train high noncold')]:
    sid=firstkey('/research_review/'+ending,'CHIFENG_H96_COLD_AWARE_TRAINING_R2_FORMAL')
    a=table(sid,'existing matched Train final-checkpoint predictions')
    a=a[a.method.isin(['A0','A3'])].copy()
    assert a.groupby(['method','seed','date','target']).size().eq(96).all()
    for key,z in a.groupby(['method','seed','date','target']):
        train.append(dict(zip(['method','seed','date','target'],key))|dict(domain=domain,MAE=abs(z.phys-z.truth).mean(),RMSE=np.sqrt(np.mean((z.phys-z.truth)**2)),Bias=(z.phys-z.truth).mean(),source_asset_id=sid))
train=pd.DataFrame(train)
train=train.merge(w[['date','cold','high_non_cold','severity','A3_weight']],on='date',validate='many_to_one')
assert train.date.nunique()==30 and len(train)==30*2*2*3
csv('C_A3_COVERAGE/TRAIN_MATCHED_ERRORS_AND_WEIGHTS.csv',train)
t=train.pivot(index=['seed','domain','date','target','A3_weight','severity','cold','high_non_cold'],columns='method',values='MAE').reset_index()
t['A3_minus_A0_MAE']=t.A3-t.A0;t['MAE_change_percent']=100*(t.A3/t.A0-1)
csv('C_A3_COVERAGE/TRAIN_PAIRED_WEIGHT_ERRORS.csv',t)
correlations=[]
for (seed,target),a in t.groupby(['seed','target']):
    correlations.append(dict(seed=seed,target=target,n_dates=len(a),weight_vs_A3_MAE_pearson=corr(a.A3_weight,a.A3),
        weight_vs_A3_minus_A0_pearson=corr(a.A3_weight,a.A3_minus_A0_MAE),
        weight_vs_A3_minus_A0_spearman=corr(a.A3_weight.rank(),a.A3_minus_A0_MAE.rank())))
csv('C_A3_COVERAGE/TRAIN_WEIGHT_ERROR_RELATIONSHIPS.csv',correlations)
write('C_A3_COVERAGE/COVERAGE_STATUS.json',dict(legal_train_dates=262,paired_train_dates=30,missing_train_error_dates=232,coverage='9 Cold plus 21 high-severity non-Cold; selected subset',ESS=ess,relative_ESS=ess/262,
    top1_weight_share=ordered.iloc[0].A3_weight/w.A3_weight.sum(),top10_weight_share=ordered.head(10).A3_weight.sum()/w.A3_weight.sum(),top20_weight_share=ordered.head(20).A3_weight.sum()/w.A3_weight.sum()))
# Match key aggregate metrics with the already-published independent review tables.
old_path=B/'TARGET_METRICS.csv';reg(old_path,'previously verified official target aggregates')
old=pd.read_csv(old_path,float_precision='round_trip')
for row in overall[overall.method!='Persistence'].itertuples():
    exp='A3' if row.method in ['A0','A3'] else 'H2_H3'
    prior=old[(old.experiment==exp)&old.method.eq(row.method)&old.seed.eq(row.seed)&old.domain.eq(row.domain)&old.target.eq(row.target)].iloc[0]
    np.testing.assert_allclose([row.MAE,row.RMSE,row.Bias,row.ramp_MAE,row.ramp_RMSE],[prior.MAE,prior.RMSE,prior.Bias,prior.Ramp_MAE,prior.Ramp_RMSE],atol=1e-8,rtol=0)
csv('SOURCE_INPUT_MANIFEST.csv',sources)
write('RUN_VERIFICATION.json',dict(status='ANALYSIS_PASS',input_head='f823b86ccdefb6282d56c734c88c7518864cbc02',
    prediction_rows=len(pred),persistence_rows=len(persist),persistence_valid_dates={k:len(v) for k,v in domains.items()},
    target_domain_rows=len(overall),daily_rows=len(daily),lead_segment_rows=len(segment),
    paired_train_dates=30,source_inputs=len(sources),fit_calls=0,forward_calls=0,generation_calls=0,final_test_accesses=0))
write('PARAMETERS.json',dict(lead_segments='frozen 00-06h/06-12h/12-18h/18-24h, slots 1-24/25-48/49-72/73-96',
    difference_lag_slots=list(range(-8,9)),lag_positive='prediction difference lags observed difference',
    ramp_level_threshold='strictly > frozen Train q90',ramp_threshold=ramp_thr,train_power_span=span,
    gate_state_bins='existing [0,1/3),[1/3,2/3),[2/3,1]',gate_near_boundary='abs(g-1)>=0.45',
    cold_val_dates=['2022-11-28','2022-11-29','2022-11-30'],power_units='native source power unit; unverified physical unit',
    dependencies=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,platform=platform.platform())))
print('P0 A/B/C analysis complete',len(overall),len(daily),'rows')
