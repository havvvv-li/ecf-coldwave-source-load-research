import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cold_weights import ess,calibrate,date_plan,SEEDS
from frozen_allocation import compare_csv,compare_json
from h96_data import read,require
ARMS=("D1-SC","D1-T","D1-C","D1-R")
PERMUTATION_SEED=20261118

def derive(days,root,fixture=False):
    original,table,calibration,score=calibrate(days)
    if not fixture:
        compare_csv(root/"C_R_TRAIN_SEVERITY.csv",table)
        compare_json(calibration,read(root/"TRAIN_ONLY_WEIGHT_CALIBRATION.json"))
        # Read the verified frozen severities rather than fitting a new mapping.
        table=pd.read_csv(root/"C_R_TRAIN_SEVERITY.csv",float_precision="round_trip")
    legal=days.history_train
    months=pd.to_datetime(table.date).dt.month.to_numpy()
    cold=table.cold.to_numpy().astype(bool)
    w3=table.A3_weight.to_numpy()
    rng=np.random.default_rng(PERMUTATION_SEED)
    source=np.arange(len(table))
    singleton=[]
    for month in sorted(set(months)):
        for flag in (False,True):
            idx=np.flatnonzero((months==month)&(cold==flag))
            if len(idx)>1:
                shuffled=rng.permutation(idx)
                source[shuffled]=np.roll(shuffled,int(rng.integers(1,len(idx))))
                require(np.all(source[idx]!=idx),"derangement")
            elif len(idx)==1:
                singleton.append(str(table.date.iloc[idx[0]]))
    sc=w3[source]
    require(np.array_equal(np.sort(sc),np.sort(w3)),"SC global multiset")
    for month in sorted(set(months)):
        for flag in (False,True):
            idx=np.flatnonzero((months==month)&(cold==flag))
            require(np.array_equal(np.sort(sc[idx]),np.sort(w3[idx])) and
                    math.fsum(sc[idx])==math.fsum(w3[idx]),"SC strata exact mass")
    can_move=source!=np.arange(len(table))
    changed=~np.isclose(sc,w3,rtol=8*np.finfo(float).eps,atol=8*np.finfo(float).eps)
    high=table.high_non_cold.to_numpy().astype(bool)
    original_corr=float(spearmanr(w3,table.severity).statistic)
    new_corr=float(spearmanr(sc,table.severity).statistic)
    movable_fraction=float(changed[can_move].mean()) if can_move.any() else 0.
    high_fraction=float(changed[high].mean()) if high.any() else 0.
    sc_valid=movable_fraction>=.8 and high_fraction>=.7 and original_corr-new_corr>=.05
    audit=dict(seed=PERMUTATION_SEED,permutable=int(can_move.sum()),changed=int(changed.sum()),
               changed_permutable_fraction=movable_fraction,high_count=int(high.sum()),
               high_changed=int(changed[high].sum()),high_changed_fraction=high_fraction,
               original_score_spearman=original_corr,permuted_score_spearman=new_corr,
               original_permuted_weight_pearson=float(np.corrcoef(w3,sc)[0,1]),
               absolute_mass_reallocated=float(np.abs(w3-sc).sum()),singleton_dates=singleton,
               validity="PASS" if sc_valid else "NO-GO")
    target=calibration["A3_ESS"]
    weights={"D1-SC":sc}
    diagnostics={"D1-SC":dict(lambda_=None,ESS=ess(sc),max=float(sc.max()),
                                          cold_share=float(sc[cold].sum()/sc.sum()))}
    for arm,column in (("D1-T","severity_T"),("D1-C","severity_C"),("D1-R","severity_R")):
        s=table[column].to_numpy()
        def normalized(lam):
            z=np.exp(lam*(s-s.max()))
            return z/z.mean()
        lo,hi=0.,1.
        while ess(normalized(hi))>target and hi<1024:
            hi*=2
        for _ in range(90):
            mid=(lo+hi)/2
            if ess(normalized(mid))>target:
                lo=mid
            else:
                hi=mid
        w=normalized(hi)
        require(abs(ess(w)-target)<1e-12 and w.max()<=6.,"component ESS/cap")
        weights[arm]=w
        diagnostics[arm]=dict(lambda_=hi,ESS=ess(w),max=float(w.max()),min=float(w.min()),
                             cold_share=float(w[cold].sum()/w.sum()),high_noncold_share=float(w[high].sum()/w.sum()))
    if not fixture:
        refs={"D1-T":(2.93586,3.08314,.0952),"D1-C":(2.93586,3.08314,.0114),"D1-R":(2.81133,3.27808,.0913)}
        for arm,(lam,mx,share) in refs.items():
            d=diagnostics[arm]
            require(abs(d["lambda_"]-lam)<1e-4 and abs(d["max"]-mx)<1e-4 and
                    abs(d["cold_share"]-share)<.00015,"independent Train reference "+arm)
    permutation=pd.DataFrame(dict(date=table.date,month=months,cold=table.cold,
                      source_date=table.date.iloc[source].to_numpy(),source_index=source,
                      original_A3_weight=w3,SC_weight=sc,weight_changed=changed))
    output=table.copy()
    for arm,w in weights.items():
        output[arm]=w
    lookup={}
    for arm,w in weights.items():
        x=np.ones(len(days.dates))
        x[legal]=w
        lookup[arm]=x
    summary=dict(status="PASS" if sc_valid else "NO-GO",target_ESS=target,SC=audit,
                 components=diagnostics,original_A3=calibration)
    return lookup,output,permutation,summary,score
