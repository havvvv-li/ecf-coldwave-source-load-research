import csv
import io
import json
import zipfile

import numpy as np

from h96_data import TARGETS, grid, require, sha

REFERENCE = "V2_REFERENCE.zip"
REFERENCE_SHA = "c092dfef3357ae8ecc1ac3141490b233a74cdae1224cae324467ebf285ee65b2"
PREFIX = "CHIFENG_H96_DAYAHEAD_PILOT_RESEARCH_REVIEW/"
V2_PLAN = "3cfbd5d0b48ebda90e23a8f53cb2c557011c0558cfdfa776b1d5c46bf9211dc8"

def reference(root, days, domain, synthetic=False):
    ids = days.domains[domain]
    keys = {(a,s) for a in ("V2-A","V2-C","V2-D") for s in (42,3407)}
    keys |= {("lag96",0), ("LightGBM-weather",0)}
    if synthetic:
        return {k: days.power[days.previous[ids]].copy() for k in keys}
    require(sha(root/REFERENCE)==REFERENCE_SHA, "V2 archive identity")
    times = grid(days.dates[ids],96,15)
    time_index = {str(t):i for i,t in enumerate(times.ravel())}
    arrays = {key: np.full((len(ids),96,3), np.nan) for key in keys}
    with zipfile.ZipFile(root/REFERENCE) as archive:
        receipt = json.loads(archive.read(PREFIX+"RESEARCH_COMPLETE.json"))
        require(receipt["binding"] == V2_PLAN, "V2 formal binding")
        with archive.open(PREFIX+domain+"_POINTWISE.csv") as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")):
                source = row["method"]
                method = {"lag96":"lag96","LightGBM":"LightGBM-weather"}.get(source,"V2-"+source)
                key = method,int(row["seed"])
                if key not in arrays:
                    continue
                require(row["domain"]==domain, "V2 reference domain")
                d,q = divmod(time_index[row["target_time"]],96)
                t = TARGETS.index(row["target"])
                require(np.isnan(arrays[key][d,q,t]) and float(row["truth"])==days.power[ids[d],q,t],
                        "V2 target pairing")
                arrays[key][d,q,t] = float(row["raw"])
    require(all(np.isfinite(data).all() for data in arrays.values()), "V2 prediction coverage")
    return arrays

def transition_diagnostics(days):
    train = days.history_train
    real = days.power[train,0] - days.power[days.previous[train],-1]
    p95, p99, maximum = np.quantile(np.abs(real),.95,axis=0), np.quantile(np.abs(real),.99,axis=0), np.abs(real).max(0)
    floor, ceiling = days.power[days.domains["Train"]].min((0,1)), days.power[days.domains["Train"]].max((0,1))
    rows = []
    for j,i in enumerate(days.cold):
        prev = days.previous[i]
        require(prev in train or prev in days.domains["Train"], "cold previous day is outside Train")
        for k,draw in enumerate(days.draw):
            for t,target in enumerate(TARGETS):
                y = days.generated[j,k,:,t]
                delta = float(y[0]-days.power[prev,-1,t])
                night_nonzero = int(np.count_nonzero(y[days.night[i]])) if target=="pv" else 0
                require(night_nonzero==0, "illegal PV night label")
                rows.append(dict(date=str(days.dates[i]), previous_date=str(days.dates[prev]),
                                 draw=int(draw), target=target, previous_last=float(days.power[prev,-1,t]),
                                 generated_first=float(y[0]), delta=delta,
                                 train_abs_delta_p95=float(p95[t]), train_abs_delta_p99=float(p99[t]),
                                 train_abs_delta_max=float(maximum[t]), over_p99=int(abs(delta)>p99[t]),
                                 over_train_max=int(abs(delta)>maximum[t]), generated_min=float(y.min()),
                                 generated_max=float(y.max()), train_min=float(floor[t]), train_max=float(ceiling[t]),
                                 below_train=int((y<floor[t]).sum()), above_train=int((y>ceiling[t]).sum()),
                                 negative=int((y<0).sum()), night_nonzero=night_nonzero,
                                 paired_day_mae=float(np.abs(y-days.power[i,:,t]).mean())))
    return rows
