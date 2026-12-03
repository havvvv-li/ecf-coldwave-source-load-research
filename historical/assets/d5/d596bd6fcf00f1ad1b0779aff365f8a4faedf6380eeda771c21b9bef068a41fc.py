from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parents[2]
params=json.loads((O/'07_REPRODUCIBILITY/parameters.json').read_bytes())
targets=params['targets']; threshold=dict(zip(targets,params['ramp_threshold']))
periods=['00–06','06–12','12–18','18–24']
def save(o,name,d):d.to_csv(o/(name+'.csv'),index=False,encoding='utf-8-sig')
def one(y,p):
    e=p-y
    return dict(n=len(y),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),Bias=e.mean(),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2) if np.ptp(y)>0 else np.nan)
def ratio(a,b):return a/b if b else np.nan
def day(a):
    y=a.truth.to_numpy();p=a.phys.to_numpy(); dx=np.diff(y);dp=np.diff(p)
    e=dp-dx
    dy=np.sign(dx); dd=np.sign(dp)
    def turnaround(delta):
        # Strict sign reversal. Equal neighbors carry no turn.
        return np.flatnonzero(delta[1:]*delta[:-1]<0)+1
    yy,pp=turnaround(dx),turnaround(dp)
    lags=[]
    for lag in range(-8,9):
        s,t=(dx[:-lag],dp[lag:]) if lag>0 else ((dx[-lag:],dp[:lag]) if lag<0 else (dx,dp))
        lags.append((np.corrcoef(s,t)[0,1] if np.std(s)>0 and np.std(t)>0 else np.nan,lag))
    finite=[(r,-abs(l),-l,l) for r,l in lags if np.isfinite(r)]
    best=max(finite) if finite else (np.nan,0,0,np.nan)
    return {**one(y,p),'cumulative_sample_error':sum(p-y),'energy_error_native_unit_h':.25*sum(p-y),
        'truth_peak':y.max(),'forecast_peak':p.max(),'peak_error':p.max()-y.max(),'truth_peak_slot':y.argmax(),'forecast_peak_slot':p.argmax(),
        'peak_time_error_min':15*(p.argmax()-y.argmax()),'valley_error':p.min()-y.min(),
        'truth_valley':y.min(),'forecast_valley':p.min(),'valley_time_error_min':15*(p.argmin()-y.argmin()),
        'truth_sd':np.std(y),'forecast_sd':np.std(p),'sd_ratio':ratio(np.std(p),np.std(y)),'truth_range':np.ptp(y),'forecast_range':np.ptp(p),'range_ratio':ratio(np.ptp(p),np.ptp(y)),
        'truth_q05':np.quantile(y,.05),'forecast_q05':np.quantile(p,.05),'truth_q95':np.quantile(y,.95),'forecast_q95':np.quantile(p,.95),
        'ramp_MAE':abs(e).mean(),'ramp_RMSE':np.sqrt(np.mean(e**2)),'truth_max_up_slot':dx.argmax()+1,'forecast_max_up_slot':dp.argmax()+1,
        'truth_max_down_slot':dx.argmin()+1,'forecast_max_down_slot':dp.argmin()+1,'max_up_timing_error_min':15*(dp.argmax()-dx.argmax()),'max_down_timing_error_min':15*(dp.argmin()-dx.argmin()),
        'max_up_amp_error':dp.max()-dx.max(),'max_down_amp_error':dp.min()-dx.min(),'truth_turns':len(yy),'forecast_turns':len(pp),'truth_turns_matched_pm15min':sum(any(abs(z-pp)<=1) for z in yy),
        'best_diff_corr':best[0],'best_diff_lag_min':15*best[-1]}
for tag,folder,base in [('P1','04_P1_FORECAST_DIAGNOSTIC','A0'),('P2','05_P2_H96_DIAGNOSTIC','O4')]:
    out=O/folder; figdir=out/(tag+'_diagnostic_figures');figdir.mkdir(exist_ok=True)
    x=pd.read_csv(out/(tag+'_pointwise_input.csv'),float_precision='round_trip')
    x=x.sort_values(['method','seed','date','target','lead_minutes'])
    x['residual']=x.phys-x.truth
    groups=['method','seed','date','target']
    x['truth_delta']=x.groupby(groups).truth.diff();x['prediction_delta']=x.groupby(groups).phys.diff()
    x['ramp_error']=x.prediction_delta-x.truth_delta
    x['ramp_threshold']=x.target.map(threshold)
    x['ramp_regime']=np.select([x.truth_delta.isna(),x.truth_delta>=x.ramp_threshold,x.truth_delta<=-x.ramp_threshold],['day_boundary','fast_up','fast_down'],default='other')
    x['period']=pd.cut(x.lead_minutes-15,bins=[0,360,720,1080,1440],labels=periods,right=False).astype(str)
    save(out,tag+'_residuals',x)
    daily=[]; seg=[]; ramps=[]; aggregate=[]
    for keys,a in x.groupby(groups):
        meta=dict(zip(groups,keys));daily.append(dict(**meta,**day(a)))
        for k,b in a.groupby('period'):seg.append(dict(**meta,period=k,**one(b.truth.to_numpy(),b.phys.to_numpy())))
        for k,b in a.query("ramp_regime!='day_boundary'").groupby('ramp_regime'):
            e=b.ramp_error.to_numpy(); ramps.append(dict(**meta,ramp_regime=k,n=len(b),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),Bias=e.mean(),level_MAE=abs(b.residual).mean(),direction_match=np.mean(np.sign(b.truth_delta)==np.sign(b.prediction_delta))))
    for (m,s,t),a in x.groupby(['method','seed','target']):
        e=a.ramp_error.dropna()
        aggregate.append(dict(method=m,seed=s,target=t,**one(a.truth.to_numpy(),a.phys.to_numpy()),ramp_MAE=abs(e).mean(),ramp_RMSE=np.sqrt(e.pow(2).mean())))
    d=pd.DataFrame(daily);q=pd.DataFrame(seg);u=pd.DataFrame(ramps);a=pd.DataFrame(aggregate)
    for name,df,g in [('metrics',a,['method','target']),('daily_metrics',d,['method','date','target']),('period_metrics',q,['method','date','target','period']),('ramp_metrics',u,['method','date','target','ramp_regime'])]:
        mean=df.groupby(g).mean(numeric_only=True).drop(columns=['seed']).reset_index().assign(seed='mean_42_3407')
        save(out,tag+'_'+name,pd.concat([df,mean],ignore_index=True))
    for name,frame,keys in [('seed_comparison',d,['date','target']),('overall_pairing',a,['target'])]:
        ref=frame.query('method==@base').set_index(['seed']+keys)
        f=frame.join(ref[['MAE','RMSE','ramp_MAE']].add_prefix('baseline_'),on=['seed']+keys)
        f['MAE_change_pct']=100*(f.MAE/f.baseline_MAE-1)
        f['RMSE_change_pct']=100*(f.RMSE/f.baseline_RMSE-1)
        if tag=='P2':
            hh=frame.query("method=='H2'").set_index(['seed']+keys)
            f=f.join(hh[['MAE','RMSE','ramp_MAE']].add_prefix('H2_'),on=['seed']+keys)
            f['delta_vs_H2_MAE']=f.MAE-f.H2_MAE
        save(out,tag+'_'+name,f)
    dates=x.date.unique(); methods=[base]+[m for m in x.method.unique() if m!=base]; seedlist=[42,3407]
    colors=dict(zip(methods,['#3c75b0','#12836b','#bb6038']))
    def fig(name,f):
        for ext in ('png','svg'):f.savefig(figdir/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(f)
    for mode in ['forecast','residual','ramp_response']:
        if mode=='ramp_response' and tag=='P1':continue
        f,axes=plt.subplots(3,3,figsize=(13,8),sharex=True,layout='constrained')
        for i,t in enumerate(targets):
            for j,z in enumerate(dates):
                ax=axes[i,j]; subset=x.query('date==@z and target==@t')
                yy=(subset.query('method==@base and seed==42'))
                col,pcol={'forecast':('truth','phys'),'residual':(None,'residual'),'ramp_response':('truth_delta','prediction_delta')}[mode]
                ts=(yy.lead_minutes-15)/60
                if col:ax.plot(ts,yy[col],c='#262626',lw=1.35,label='Observed')
                else:ax.axhline(0,c='#262626',lw=.75)
                if mode=='ramp_response':
                    for time in ts[yy.ramp_regime.isin(['fast_up','fast_down'])]:ax.axvspan(time-.125,time+.125,color='#dddce8',alpha=.5,lw=0)
                for m in methods:
                    for s in seedlist:
                        zz=subset.query('method==@m and seed==@s')
                        ax.plot(ts,zz[pcol],c=colors[m],ls='-' if s==42 else '--',lw=.95,alpha=.85,label=f'{m} S{s}')
                ax.grid(alpha=.16)
                if i==0:ax.set_title(z)
                if j==0:ax.set_ylabel(t+'\n(native power units)')
                if i==2:ax.set_xlabel('Local hour')
        handles,labels=axes[0,0].get_legend_handles_labels();f.legend(handles,labels,loc='outside lower center',ncol=len(labels),frameon=False)
        f.suptitle(f'{tag} | Cold-Val | {mode.replace("_"," ")}')
        fig(mode,f)
    for mode in (['period_mae','peak_ramp'] if tag=='P1' else ['daily_mae','amplitude','seed_stability']):
        f,axes=plt.subplots(1,3,figsize=(12,3.65),layout='constrained')
        for t,ax in zip(targets,axes):
            for m in methods:
                for s in seedlist:
                    if mode=='period_mae':
                        z=q.query('target==@t and method==@m and seed==@s').groupby('period').MAE.mean().reindex(periods)
                        ax.plot(range(len(z)),z,'o-' if s==42 else 's--',color=colors[m],label=f'{m} S{s}');ax.set(xticks=range(4),xticklabels=periods,ylabel='MAE (native power units)')
                    elif mode=='peak_ramp':
                        z=d.query('target==@t and method==@m and seed==@s')
                        ax.scatter(z.peak_error,z.ramp_MAE,c=colors[m],marker='o' if s==42 else 's',label=f'{m} S{s}')
                        for row in z.itertuples():ax.annotate(row.date[-2:],(row.peak_error,row.ramp_MAE),fontsize=6,alpha=.65)
                        ax.axvline(0,c='#333',lw=.6);ax.set(xlabel='Peak error (native units)',ylabel='Ramp MAE (native units)')
                    else:
                        z=d.query('target==@t and method==@m and seed==@s').set_index('date').reindex(dates)
                        col={'daily_mae':'MAE','amplitude':'range_ratio','seed_stability':'MAE'}[mode]
                        if mode=='seed_stability':
                            z=z.MAE-d.query('target==@t and method==@base and seed==@s').set_index('date').reindex(dates).MAE
                            ax.axhline(0,c='#333',lw=.6);yl='MAE minus O4 (native units)'
                        else:
                            z=z[col]; yl='Forecast / observed range' if mode=='amplitude' else 'MAE (native units)'
                            if mode=='amplitude':ax.axhline(1,c='#333',lw=.6)
                        ax.plot(range(3),z,'o-' if s==42 else 's--',color=colors[m],label=f'{m} S{s}');ax.set(xticks=range(3),xticklabels=[k[5:] for k in dates],ylabel=yl)
            ax.set_title(t);ax.grid(alpha=.18)
        h,l=axes[0].get_legend_handles_labels();f.legend(h,l,loc='outside lower center',ncol=len(l),frameon=False)
        f.suptitle(f'{tag} | Cold-Val, 2022-11-28 to 30 | {mode.replace("_"," ")}')
        fig(mode,f)
