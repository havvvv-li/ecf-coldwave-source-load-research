import hashlib
import numpy as np
import torch

import ca
from assets import historical,predictions
from cold_weights import SEEDS,date_plan
from h96_fit import digest,predict,CONFIG,DirectTCN
from h96_data import load,read,sha,require,project
from runtime import canonical

FORMAL="CHIFENG_H96_COLD_AWARE_TRAINING_R2_FORMAL"
READY="CHIFENG_H96_COLD_AWARE_TRAINING_PRODUCTION_READY_R2"
EXPECTED_PLAN="fbb988eb2f9c30daa02f9d330ad65dbabc80daf88b398b19e9bdc1a7df119231"

def locate(root,days,ids):
    assets,paths=historical(root,days,ids)
    a0home,a0=ca.a0_assets(days,assets)
    home=root.parent/FORMAL
    production=root.parent/READY
    plan=read(home/"RUN_IDENTITY.json")
    final=read(home/"COMPLETE.json")
    require(canonical(plan)==EXPECTED_PLAN==final["plan_sha256"] and final["status"]=="COMPLETE","CA R2 formal")
    signed=read(production/"CA_APPROVED.json")
    require(signed["plan"]==plan and signed["approved_plan_sha256"]==EXPECTED_PLAN,"CA R2 approval")
    for n,h in plan["sources"].items():
        require(sha(production/n)==h,"CA R2 source "+n)
    for filename in ("ca.py","cold_weights.py","h96_data.py","h96_fit.py","frozen_allocation.py","runtime.py"):
        require(sha(root/"src"/filename)==sha(production/"src"/filename),"frozen reused code "+filename)
    for filename in ("C_R_TRAIN_SEVERITY.csv","TRAIN_ONLY_WEIGHT_CALIBRATION.json","SAMPLING_AND_WEIGHT_AUDIT.csv"):
        require(sha(root/filename)==sha(production/filename),"original supervision bytes")
    for arm in ("A1","A2","A3"):
        for seed in SEEDS:
            key=f"{arm}-S{seed}"
            r=final["fits"][key]
            require(r==read(home/key/"COMPLETE.json") and r["step"]==2000 and r["parameters"]==5267 and
                    r["exposures"]==80000 and sha(home/key/"checkpoint.pt")==r["checkpoint_sha256"] and
                    r["binding"]["sampler"]==digest(date_plan(days,arm,seed,2000)),"CA R2 fit "+key)
    initial_checks={}
    with torch.random.fork_rng():
        for seed in SEEDS:
            torch.manual_seed(seed)
            model=DirectTCN(15,16,True)
            initial=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            require(sum(p.numel() for p in model.parameters())==5267 and
                    initial==final["fits"][f"A3-S{seed}"]["initial"]==a0["models"][str(seed)]["receipt"]["initialization"],
                    "new D1/A0/A3 initialization")
            require(digest(date_plan(days,"D1-SC",seed,2000))==a0["models"][str(seed)]["receipt"]["binding"]["sampler"],
                    "D1/A0 full natural sampling")
            initial_checks[str(seed)]=initial
    review=home/"research_review"
    rec=read(review/"COMPLETE.json")
    require(rec["plan"]==EXPECTED_PLAN and rec["fits"]==final["fits"] and
            sha(home/"research_review.zip")==final["archive_sha256"],"CA evaluation receipt")
    for n,h in rec["files"].items():
        require(sha(review/n)==h,"CA evaluation member "+n)
    companion=root.parent/"CHIFENG_H96_CA_R2_FORMAL_CHATGPT_REVIEW.zip"
    identity=dict(data=ids,history=assets,A0=a0,initialization=initial_checks,CA_R2_plan=EXPECTED_PLAN,CA_R2_receipts=final["fits"],
                  CA_R2_review_zip=final["archive_sha256"],CA_R2_chatgpt_zip=sha(companion),
                  evaluation_members=rec["files"])
    return identity,home,a0home

def historical_predictions(home,domain,days,ids,names=None):
    require(domain in ("Cold-Val","Ordinary Val","Train Cold","Train high noncold","Ordinary high severity"),
            "domain outside authorized development support")
    names=names or {a:a for a in ("A0","A1","A2","A3")}
    return predictions(home/"research_review"/(domain+"_POINTWISE.csv"),names,days,ids)

def replay_anchors(days,home,a0home):
    checks=[]
    for domain in ("Cold-Val","Ordinary Val","Train Cold","Train high noncold"):
        ids=days.domains[domain] if domain in days.domains else days.cold if domain=="Train Cold" else None
        if ids is None:
            from cold_weights import calibrate
            _,_,meta,s=calibrate(days)
            tr=days.history_train
            ids=tr[(s[tr]>=meta["high_severity_threshold"])&~np.isin(tr,days.cold)]
        refs=historical_predictions(home,domain,days,ids,{"A0":"A0","A3":"A3"})
        for method in ("A0","A3"):
            for seed in SEEDS:
                checkpoint=(a0home/f"S1-REF-S{seed}" if method=="A0" else home/f"A3-S{seed}")/"checkpoint.pt"
                y=predict(days,checkpoint,True,CONFIG,ids)
                err=float(np.abs(y-refs[method,seed][0]).max())
                require(err<=1e-8 and np.allclose(project(y,days.night[ids]),refs[method,seed][1],rtol=0,atol=1e-8),
                        "anchor replay")
                checks.append(dict(domain=domain,method=method,seed=seed,max_raw_delta=err))
    return checks
