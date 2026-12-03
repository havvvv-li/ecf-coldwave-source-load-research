"""Train-fixed weather-state groups; no fitting or development threshold selection."""
import numpy as np
import pandas as pd
from cold_weights import severity

def state_metrics(days,domain,ids,predictions):
    raw,score,threshold,support,components=severity(days)
    train=days.history_train
    values={"severity_T":components[:,0],"severity_C":components[:,1],"severity_R":components[:,2],
            "ground_wind_mean":days.weather[...,4].mean(1),"diffuse_mean":days.weather[...,7].mean(1)}
    rows=[]
    for feature,value in values.items():
        boundaries=np.unique(np.quantile(value[train],[.25,.5,.75]))
        bins=np.searchsorted(boundaries,value[ids],side="right")
        for bin_ in np.unique(bins):
            selected=bins==bin_
            truth=days.power[ids[selected]]
            for (arm,seed),(_,phys) in predictions.items():
                error=phys[selected]-truth
                for j,target in enumerate(("wind","pv","load")):
                    masks={"all":np.ones(error.shape[:2],bool)}
                    if j==1:
                        masks["PV effective daylight"]=(~days.night[ids[selected]])&(truth[...,1]>days.pv_threshold)
                    for group,mask in masks.items():
                        e=error[...,j][mask]
                        rows.append(dict(domain=domain,arm=arm,seed=seed,feature=feature,bin=int(bin_),
                                         train_thresholds="|".join(map(str,boundaries)),group=group,target=target,
                                         days=int(selected.sum()),points=int(len(e)),
                                         mae=float(np.abs(e).mean()) if len(e) else None,
                                         normalized_mae=float(np.abs(e).mean()/days.span[j]) if len(e) else None,
                                         bias=float(e.mean()) if len(e) else None))
    return rows

def monthly_weights(table):
    rows=[]
    months=pd.to_datetime(table.date).dt.month.to_numpy()
    for arm in ("A3_weight","D1-SC","D1-T","D1-C","D1-R"):
        w=table[arm].to_numpy()
        for month in sorted(set(months)):
            selected=months==month
            rows.append(dict(arm=arm,month=int(month),days=int(selected.sum()),
                             weight_share=float(w[selected].sum()/w.sum()),mean=float(w[selected].mean())))
    return rows
