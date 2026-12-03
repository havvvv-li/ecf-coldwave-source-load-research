from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import wasserstein_distance,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parents[2]/'03_GENERATION_QUALITY'
F=O/'generation_diagnostic_figures';F.mkdir(exist_ok=True)
def save(name,rows): pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
def figsave(name,f):
    for suffix in ('png','svg'): f.savefig(F/(name+'.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(f)
with np.load(O/'generation_input.npz') as z:
    d=z['dates'].astype(str); g=z['raw']; r=z['truth'][:,None]; night=z['night'].astype(bool)
    span=z['span']; lo=z['train_min']; hi=z['train_max']; th=z['threshold']; w=z['weather']; prev=z['prev']; jump=z['train_jump']
assert (g.shape,r.shape)==((9,4,96,3),(9,1,96,3))
targets=['Wind','PV','Load']; phases={'Real':r,'Generated':g}
marg=[]; daily=[]; ac=[]; dynamics=[]; joint=[]; diversity=[]; cond=[]; bins=[]; physical=[]
def stat(a):
    a=a.ravel()
    return dict(n=len(a),mean=a.mean(),sd=a.std(),median=np.median(a),**{f'q{p:02d}':np.percentile(a,p) for p in [5,25,75,95]})
def corr(a,b):
    if np.std(a)==0 or np.std(b)==0:return np.nan
    return np.corrcoef(a,b)[0,1]
rng=np.random.default_rng(3407)
directions=rng.normal(size=(3,256)); directions/=np.linalg.norm(directions,axis=0)
for day,ix in [('pooled',np.arange(9)),*[(t,np.array([i])) for i,t in enumerate(d)]]:
    for j,target in enumerate(targets):
        a,b=g[ix,:,:,j],r[ix,:,:,j]
        dist=wasserstein_distance(a.ravel(),b.ravel())
        for source,c in [('Real',b),('Generated',a)]:
            marg.append(dict(date=day,target=target,source=source,W1=dist,W1_train_span=dist/span[j],**stat(c)))
    a=(g[ix]/span).reshape(-1,3)@directions;b=(r[ix]/span).reshape(-1,3)@directions
    v=np.array([wasserstein_distance(x,y) for x,y in zip(a.T,b.T)])
    joint.append(dict(date=day,metric='sliced_W1',value=v.mean(),n_gen=len(a),n_real=len(b),projections=256,seed=3407))
    for source,values in phases.items():
        z=values[ix]
        for i in range(3):
            for j in range(3):
                for lag in [-12,-8,-4,-1,0,1,4,8,12]:
                    x,y=(z[:,:,0:96-lag,i],z[:,:,lag:,j]) if lag>=0 else (z[:,:,-lag:,i],z[:,:,:96+lag,j])
                    joint.append(dict(date=day,metric='cross_correlation',source=source,first=targets[i],second=targets[j],lag=lag,value=corr(x.ravel(),y.ravel())))
for source,z in phases.items():
    for i,date in enumerate(d):
        for b in range(z.shape[1]):
            p=z[i,b]; diff=np.diff(p,axis=0)
            for j,target in enumerate(targets):
                x=p[:,j]; delta=diff[:,j]; high=np.quantile(r[:,:,:,j],.95); low=np.quantile(r[:,:,:,j],.05)
                power=x>0.01*(hi[1]-lo[1]); daylight=~night[i]; active=np.flatnonzero(power&daylight); dayidx=np.flatnonzero(daylight)
                daily.append(dict(source=source,date=date,draw=b if source=='Generated' else -1,target=target,peak=x.max(),valley=x.min(),peak_slot=x.argmax(),valley_slot=x.argmin(),range=np.ptp(x),high_minutes=15*sum(x>=high),low_minutes=15*sum(x<=low),high_cutoff=high,low_cutoff=low,max_up=delta.max(),max_down=delta.min(),pv_guard_start_slot=dayidx[0] if j==1 else np.nan,pv_guard_end_slot=dayidx[-1] if j==1 else np.nan,pv_active_minutes=15*len(active) if j==1 else np.nan,pv_first_active=active[0] if j==1 and len(active) else np.nan,pv_last_active=active[-1] if j==1 and len(active) else np.nan))
                for lag in [1,2,4,8,12,16,24,32,48]:
                    ac.append(dict(source=source,date=date,draw=b,target=target,lag=lag,value=corr(x[:-lag],x[lag:])))
                spec=np.abs(np.fft.rfft(x-x.mean()))**2
                dynamics.append(dict(source=source,date=date,draw=b,target=target,ramp_threshold=th[j],ramp_frac=np.mean(abs(delta)>=th[j]),rate_abs_p95_per_hour=np.quantile(abs(delta)*4,.95),high_freq_share=spec[24:].sum()/spec[1:].sum() if spec[1:].sum() else np.nan,**stat(delta)))
                pv=x[night[i]] if j==1 else np.array([])
                physical.append(dict(source=source,date=date,draw=b,target=target,negative=sum(x<0),outside_train=sum((x<lo[j])|(x>hi[j])),train_min=lo[j],train_max=hi[j],night_n=len(pv),night_nonzero=sum(pv!=0),night_abs_sum=abs(pv).sum(),night_abs_mean=abs(pv).mean() if len(pv) else np.nan,daylight_negative=sum(x[~night[i]]<0) if j==1 else np.nan,jump=x[0]-prev[i,j],train_jump_max=jump[:,j].max(),jump_above_train=int(abs(x[0]-prev[i,j])>jump[:,j].max())))
for i,date in enumerate(d):
    z=g[i]/span; y=r[i,0]/span
    for a in range(4):
        for b in range(a+1,4):
            err=abs(z[a]-z[b])
            diversity.append(dict(date=date,draw_a=a,draw_b=b,joint_nMAE=err.mean(),wind_nMAE=err[:,0].mean(),pv_nMAE=err[:,1].mean(),load_nMAE=err[:,2].mean(),exact_duplicate=np.array_equal(z[a],z[b]),pointwise_envelope_coverage=np.mean((y>=z.min(0))&(y<=z.max(0)))))
weather_names=['temperature','humidity','pressure','precipitation','wind_speed','direction_sin','direction_cos','diffuse_irradiance']
for source,z in phases.items():
    hourly=z.reshape(9,z.shape[1],24,4,3).mean(axis=(1,3))
    for a,target in enumerate(targets):
        y=hourly[:,:,a].ravel()
        for b,name in enumerate(weather_names):
            x=w[:,:,b].ravel()
            cond.append(dict(source=source,target=target,condition=name,n_hours=len(x),pearson=corr(x,y),spearman=spearmanr(x,y).statistic if np.ptp(x)>0 else np.nan))
            for k,(lo_,hi_) in enumerate(zip(np.unique(np.quantile(x,np.linspace(0,1,5)))[:-1],np.unique(np.quantile(x,np.linspace(0,1,5)))[1:])):
                keep=(x>=lo_)&((x<hi_)|(hi_==x.max())&(x<=hi_))
                if keep.any():bins.append(dict(source=source,target=target,condition=name,bin=k,x_mean=x[keep].mean(),y_mean=y[keep].mean(),n=keep.sum()))
for name,data in [('generation_metrics',marg),('generation_daily_metrics',daily),('generation_joint_metrics',joint),('generation_diversity_metrics',diversity),('generation_acf',ac),('generation_dynamics',dynamics),('generation_conditions',cond),('generation_condition_bins',bins),('generation_physical',physical)]:save(name,data)
comb=(g/ span).reshape(-1,3); low=np.quantile((r/span).reshape(-1,3),.1,axis=0); high=np.quantile((r/span).reshape(-1,3),.9,axis=0)
rows=[]
from itertools import product
for s,z in phases.items():
    norm=(z/span).reshape(-1,3)
    for rule in product((-1,1),repeat=3):
        sel=np.where(np.array(rule)>0,norm>=high,norm<=low).all(axis=1)
        rows.append(dict(source=s,wind=rule[0],pv=rule[1],load=rule[2],n=len(sel),count=sum(sel),fraction=sel.mean()))
save('joint_extreme_combinations',rows)
hist=json.loads((O/'formal_w1_reference.json').read_bytes())
ref=np.repeat(r[:,0].reshape(-1,3),4,axis=0)
legacy=np.random.default_rng(3407).normal(size=(3,32))
legacy/=np.linalg.norm(legacy,axis=0)
a=(g.reshape(-1,3)/span)@legacy; b=(ref/span)@legacy
recomputed=dict(joint_sliced_w1=float(abs(np.sort(a,axis=0)-np.sort(b,axis=0)).mean()),
    pooled_w1=abs(np.sort(g.reshape(-1,3),axis=0)-np.sort(ref,axis=0)).mean(0).tolist(),
    within_day_w1=abs(np.sort(g.reshape(9,384,3),axis=1)-np.sort(np.repeat(r[:,0],4,axis=1),axis=1)).mean(1).tolist())
for k in hist: np.testing.assert_allclose(hist[k],recomputed[k],atol=1e-8,rtol=0)
(O/'formal_w1_replay.json').write_text(json.dumps(recomputed,indent=2),encoding='utf8')
colors=['#22272c','#2b778e']
def grid(title):
    f,axes=plt.subplots(1,3,figsize=(12,3.4),layout='constrained');f.suptitle(title+' | Train Cold, 9 matched dates | M0-W8 S3407')
    return f,axes
for mode in ('marginal_ecdf','quantile','acf','ramp_ecdf','diversity','weather_response'):
    f,axes=grid(mode.replace('_',' ').title())
    for j,(ax,t) in enumerate(zip(axes,targets)):
        for (s,z),c in zip(phases.items(),colors):
            x=z[:,:,:,j].ravel()
            if mode.endswith('ecdf'):
                if mode.startswith('ramp'): x=np.diff(z[:,:,:,j],axis=2).ravel()
                ax.plot(np.sort(x),np.arange(1,len(x)+1)/len(x),c=c,label=s)
                ax.set(xlabel='Power increment' if mode.startswith('ramp') else 'Power (native units)',ylabel='ECDF')
                if mode.startswith('ramp'):ax.set_xlabel('15 min increment (native units)')
            elif mode=='quantile':
                q=np.linspace(.01,.99,99);ax.plot(q,np.quantile(x,q),c=c,label=s);ax.set(xlabel='Quantile',ylabel='Power (native units)')
            elif mode=='acf':
                q=pd.DataFrame(ac).query('source==@s and target==@t').groupby('lag').value.agg(['mean','std'])
                ax.plot(q.index,q['mean'],c=c,label=s);ax.fill_between(q.index,q['mean']-q['std'],q['mean']+q['std'],color=c,alpha=.13);ax.set(xlabel='Lag (15 min)',ylabel='Within-day correlation')
            elif mode=='weather_response':
                k=['wind_speed','diffuse_irradiance','temperature'][j]
                q=pd.DataFrame(bins).query('source==@s and target==@t and condition==@k')
                ax.plot(q.x_mean,q.y_mean,'o-',c=c,label=s);ax.set(xlabel=k.replace('_',' ')+' (native units)',ylabel='Power (native units)')
        if mode=='diversity':
            q=pd.DataFrame(diversity);col=t.lower()+'_nMAE'
            for i,d1 in enumerate(d):ax.scatter(np.repeat(i,6),q.loc[q.date.eq(d1),col],s=10,c=colors[1],alpha=.65)
            ax.set(xticks=range(9),xticklabels=[a[5:] for a in d],ylabel='Pair distance / Train span');ax.tick_params(axis='x',rotation=60)
        ax.set_title(t);ax.grid(alpha=.18)
    if mode!='diversity': axes[0].legend(frameon=False)
    figsave(mode,f)
f,axes=plt.subplots(3,3,figsize=(10,8),layout='constrained')
q=pd.DataFrame(daily)
for j,k in enumerate(['peak','range','high_minutes']):
    for i,t in enumerate(targets):
        a=axes[i,j]; a.boxplot([q.query('target==@t and source==@s')[k] for s in phases],tick_labels=list(phases));a.set_title(t+' | '+k);a.set_ylabel('min' if j==2 else 'Native power units')
f.suptitle('Peak, range and high-power duration | Train Cold, M0-W8 S3407')
figsave('peak_range_duration',f)
f,axes=plt.subplots(1,3,figsize=(10,3.3),layout='constrained')
mat=[np.corrcoef(z.reshape(-1,3).T) for z in phases.values()]
for a,k,z in zip(axes,['Real','Generated','Generated minus real'],mat+[mat[1]-mat[0]]):
    im=a.imshow(z,vmin=-1,vmax=1,cmap='coolwarm'); a.set(xticks=range(3),xticklabels=targets,yticks=range(3),yticklabels=targets,title=k)
    for (i,j),v in np.ndenumerate(z):a.text(j,i,f'{v:.2f}',ha='center',va='center',color='black')
f.colorbar(im,ax=axes,label='Pearson r');f.suptitle('Same-time dependence | Train Cold, M0-W8 S3407')
figsave('joint_correlation',f)
