import numpy as np
import pandas as pd
from scipy.stats import rankdata

from h96_data import require
from h96_fit import CONFIG, schedule, digest

SEEDS=(42,3407)
ARMS=("A1","A2","A3")

def sampler(days,seed,steps):
    return schedule(days,"D",seed,steps,CONFIG)

def severity(days):
    hourly=days.weather[...,0].ravel()
    ntrain=(days.domains["Train"][-1]+1)*24
    threshold=float(np.quantile(hourly[:ntrain],.1))
    c=np.zeros(len(hourly))
    c[6:]=np.maximum(0,hourly[:-6]-hourly[6:])
    # Prefix-sum window includes the current hour, limited to legitimate data.
    deficit=np.maximum(0,threshold-hourly)
    prefix=np.r_[0,np.cumsum(deficit)]
    right=np.arange(len(hourly))+1
    lengths=np.minimum(right,72)
    rolling=prefix[right]-prefix[right-lengths]
    t=-days.weather[...,0].min(1)
    cool=c.reshape(-1,24).max(1)
    exposure=rolling.reshape(-1,24).mean(1)
    raw=np.column_stack((t,cool,exposure))
    legal=days.history_train
    scores=np.empty_like(raw)
    # Midrank percentiles for ties; interpolation of this fixed Train mapping only.
    for j in range(3):
        values=raw[legal,j]
        unique=np.unique(values)
        ranks=rankdata(values,method="average")/len(legal)
        target=np.array([ranks[values==u][0] for u in unique])
        scores[:,j]=np.interp(raw[:,j],unique,target,left=target[0],right=target[-1])
    return raw,scores.mean(1),threshold,lengths.reshape(-1,24),scores

def ess(weights):
    return float(weights.sum()**2/(np.square(weights).sum()*len(weights)))

def calibrate(days):
    legal=days.history_train
    cold=np.isin(legal,days.cold)
    p=float(cold.mean())
    q=.15+.85*p
    w2=np.where(cold,q/p,(1-q)/(1-p))
    raw,score,threshold,lengths,component=severity(days)
    s=score[legal]
    target=ess(w2)
    def weights(lam):
        z=np.exp(lam*(s-s.max()))
        return z/z.mean()
    lo,hi=0.,1.
    while ess(weights(hi))>target and hi<1024:
        hi*=2
    for _ in range(90):
        mid=(lo+hi)/2
        if ess(weights(mid))>target:
            lo=mid
        else:
            hi=mid
    proposed=hi
    cap=6.
    policy="ESS matched"
    if weights(proposed).max()>cap:
        lo,hi=0.,proposed
        for _ in range(90):
            mid=(lo+hi)/2
            if weights(mid).max()<=cap:
                lo=mid
            else:
                hi=mid
        proposed=lo
        policy="weight cap first; lower concentration than ESS target"
    w3=weights(proposed)
    require(np.isclose(w2.mean(),1) and np.isclose(w3.mean(),1) and w3.max()<=cap+1e-10,"weight normalization")
    # Each individual date receives exactly the same expected coefficient under A1/A2.
    expected=.85/len(legal)+np.where(cold,.15/len(days.cold),0.)
    require(np.allclose(w2/len(legal),expected,atol=1e-15,rtol=0),"A1/A2 expected objective")
    require(abs(ess(w3)-target)<1e-10 or policy.startswith("weight cap"),"ESS policy")
    lookup={"A0":np.ones(len(days.dates)),"A1":np.ones(len(days.dates)),
            "A2":np.ones(len(days.dates)),"A3":np.ones(len(days.dates))}
    lookup["A2"][legal]=w2
    lookup["A3"][legal]=w3
    high=float(np.quantile(s,.90))
    rows=pd.DataFrame(dict(date=list(map(str,days.dates[legal])),cold=cold.astype(int),
        min_temperature=-raw[legal,0],max_6h_cooling=raw[legal,1],mean_72h_degree_hours=raw[legal,2],
        severity_T=component[legal,0],severity_C=component[legal,1],severity_R=component[legal,2],
        severity=score[legal],A2_weight=w2,A3_weight=w3,
        minimum_rolling_support=lengths[legal].min(1),high_non_cold=(~cold)&(s>=high)))
    diagnostics=dict(p=p,q=q,A2_cold_weight=float(w2[cold][0]),A2_other_weight=float(w2[~cold][0]),
       A2_expected_mean=float(w2.mean()),ESS_target=target,A2_ESS=ess(w2),A3_ESS=ess(w3),
       lambda_=proposed,policy=policy,max_weight_cap=cap,A3_max_weight=float(w3.max()),
       A2_cold_share=float(w2[cold].sum()/w2.sum()),A3_cold_share=float(w3[cold].sum()/w3.sum()),
       A3_non_cold_share=float(w3[~cold].sum()/w3.sum()),A3_non_cold_weight_mean=float(w3[~cold].mean()),
       A3_non_cold_max=float(w3[~cold].max()),non_cold_high_count=int(((~cold)&(s>=high)).sum()),
       low_temperature_threshold=threshold,high_severity_threshold=high,
       percentile_mapping="Train legal dates midrank; fixed endpoint interpolation",
       R_summary="mean of target-day 24 rolling 72h degree-hour sums")
    return lookup,rows,diagnostics,score

def date_plan(days,arm,seed,steps):
    natural=sampler(days,seed,steps)[0].copy()
    if arm=="A1":
        rng=np.random.default_rng(np.random.SeedSequence([seed,961801]))
        count=steps*6
        extra=np.concatenate([rng.permutation(days.cold) for _ in range((count+8)//9)])[:count]
        natural[:,34:]=extra.reshape(steps,6)
    return natural

def sampling_audit(days,weights,steps=2000):
    out=[]
    for seed in SEEDS:
        base=date_plan(days,"A0",seed,steps)
        for arm in ("A0",*ARMS):
            plan=date_plan(days,arm,seed,steps)
            require(np.array_equal(plan[:,:34],base[:,:34]) if arm=="A1" else np.array_equal(plan,base),
                    "paired natural stream")
            for di in days.history_train:
                count=int((plan==di).sum())
                extra=int((plan[:,34:]==di).sum()) if arm=="A1" else 0
                out.append(dict(arm=arm,seed=seed,date=str(days.dates[di]),cold=int(di in days.cold),
                                exposures=count,forced_cold_exposures=extra,weight=weights[arm][di],
                                weighted_exposure=count*weights[arm][di],plan_sha256=digest(plan)))
    return pd.DataFrame(out)
