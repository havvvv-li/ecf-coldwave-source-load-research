import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from h96_data import load, sha, read, require, project
from h96_fit import CONFIG, digest
from h96_review import metrics
from cold_weights import SEEDS, sampler

PILOT="CHIFENG_H96_DAYAHEAD_PILOT_FORMAL_V2"
WH="CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_FORMAL_V2"
WH_READY="CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_PRODUCTION_READY_V2"
PILOT_READY="CHIFENG_H96_DAYAHEAD_PILOT_PRODUCTION_READY_V2"
PILOT_PLAN="3cfbd5d0b48ebda90e23a8f53cb2c557011c0558cfdfa776b1d5c46bf9211dc8"
WH_PLAN="4b119d8b3a0d4492ad9bba64cb1e3a28b13f83b540aeece5a9c4ecc610ed149a"
REVIEW_FILES={
    "CHIFENG_H96_V2_CHATGPT_RESEARCH_REVIEW.zip":"93bcf66fbe9b0f579593fe16848f669b478e70381743ee25e2bd16cec33d5be9",
    "CHIFENG_H96_WEATHER_HISTORY_V2_CHATGPT_REVIEW.zip":"42af5dad4e680c6b875e84685f379bd2e64351e9cdc9a2d6535b216f630f4236",
    "CHIFENG_H96_DUAL_ROUTE_ROOT_CAUSE.zip":"6f646002d7dd4f0683c04548d65cc9383c2736744641b71b9688993c2602f0d1",
}

def historical(root, days, identities):
    runs=root.parent
    identity=read(runs/PILOT/"RUN_IDENTITY.json")
    require(identity["plan_sha256"]==PILOT_PLAN and identity["plan"]["config"]==CONFIG,"V2-D config")
    for rel,h in identity["plan"]["sources"].items():
        require(sha(runs/PILOT_READY/rel)==h,"V2 source "+rel)
    for name,h in REVIEW_FILES.items():
        require(sha(runs/name)==h,"historical review identity")
    bindings = {"data":identities,"history_reviews":REVIEW_FILES,"pilot_plan":PILOT_PLAN,"weather_history_plan":WH_PLAN}
    paths = {}
    for run,plan,production in ((PILOT,PILOT_PLAN,PILOT_READY),(WH,WH_PLAN,WH_READY)):
        formal=runs/run
        signed=read(formal/"RUN_IDENTITY.json")
        import hashlib
        computed=hashlib.sha256(json.dumps(signed["plan"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        require(signed["plan_sha256"]==computed==plan,"historical plan identity")
        for rel,h in signed["plan"]["sources"].items():
            require(sha(runs/production/rel)==h,"historical source "+rel)
        complete=read(formal/"COMPLETE.json")
        require(complete["status"]=="COMPLETE" and complete["plan_sha256"]==plan,"historical status")
        folder=next(formal.glob("*_RESEARCH_REVIEW"))
        receipt=read(folder/"RESEARCH_COMPLETE.json")
        require(receipt["binding"]==plan and receipt["fits"]==complete["fits"],"historical receipt")
        bindings[run]={}
        for domain in ("Cold-Val","Ordinary Val"):
            p=folder/(domain+"_POINTWISE.csv")
            require(sha(p)==receipt["members"][p.name],"historical prediction "+p.name)
            paths[(run,domain)]=p
            bindings[run][p.name]=receipt["members"][p.name]
        if run==PILOT:
            for seed in SEEDS:
                key=f"H96-D-S{seed}"
                home=formal/key
                fit=complete["fits"][key]
                require(fit==read(home/"COMPLETE.json") and fit["step"]==2000 and
                        fit["real_exposures"]==80000 and fit["enhanced_exposures"]==0 and
                        digest(*sampler(days,seed,2000))==fit["binding"]["sampler"] and
                        sha(home/"checkpoint.pt")==fit["checkpoint_sha256"],key)
                torch.manual_seed(seed)
                from h96_fit import DirectTCN
                init=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in
                                             DirectTCN(15,16,True).parameters())).hexdigest()
                require(init==fit["initialization"],"historical initialization")
                bindings[run][key]=fit
    require(len(days.history_train)==262 and len(days.cold)==9 and
            np.isin(days.cold,days.history_train).all(),"legal historical training dates")
    return bindings,paths

def predictions(p, names, days, ids):
    frames=[]
    for table in pd.read_csv(p,chunksize=80000):
        frames.append(table[table.method.isin(names)])
    f=pd.concat(frames)
    times=days.dates[ids,None].astype("datetime64[m]")+np.arange(96)*np.timedelta64(15,"m")
    out={}
    for (method,seed),block in f.groupby(["method","seed"]):
        b=block.sort_values(["target_time","target"])
        require(len(b)==len(ids)*96*3 and np.array_equal(b.target_time.to_numpy()[::3].astype("datetime64[m]"),
                times.ravel()),"prediction alignment")
        def v(k):
            return b[k].to_numpy().reshape(-1,96,3)[...,[2,1,0]]
        require(np.allclose(v("truth"),days.power[ids],rtol=0,atol=1e-9),"aligned true labels")
        require(np.allclose(v("phys"),project(v("raw"),days.night[ids]),rtol=0,atol=1e-9),"projection identity")
        out[(names[method],int(seed))]=(v("raw"),v("phys"))
    return out

def baseline_predictions(paths,days,domain):
    ids=days.domains[domain]
    pilot=predictions(paths[PILOT,domain],{"A":"V2-A","D":"V2-D","lag96":"lag96"},days,ids)
    pilot.update(predictions(paths[WH,domain],{"LightGBM-history":"LightGBM-history"},days,ids))
    require(set(pilot)=={(m,s) for m in ("V2-A","V2-D") for s in SEEDS}|{("lag96",0),("LightGBM-history",0)},
            "historical methods")
    return pilot

def verify_replay(root,days,paths):
    from h96_fit import predict
    output = {}
    for domain in ("Cold-Val","Ordinary Val"):
        ids=days.domains[domain]
        baselines=baseline_predictions(paths,days,domain)
        f0=predictions(paths[WH,domain],{"F0":"F0"},days,ids)
        for seed in SEEDS:
            c=root.parent/PILOT/f"H96-D-S{seed}"/"checkpoint.pt"
            raw=predict(days,c,True,CONFIG,ids)
            match=baselines["V2-D",seed]
            delta=float(np.max(np.abs(raw-match[0])))
            require(delta<1e-8 and np.allclose(project(raw,days.night[ids]),match[1],atol=1e-8,rtol=0),"frozen V2-D replay")
            output[(domain,seed)] = dict(domain=domain,seed=seed,max_raw_delta=delta,
                D_joint=float(np.mean(np.abs(match[1]-days.power[ids])/days.span)),
                F0_joint=float(np.mean(np.abs(f0["F0",seed][1]-days.power[ids])/days.span)))
    return list(output.values())
