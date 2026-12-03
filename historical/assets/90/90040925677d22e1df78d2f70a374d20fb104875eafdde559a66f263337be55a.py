from pathlib import Path
import tempfile
import time
import shutil
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import ca
from acceptance import fixture,equal
from cold_weights import SEEDS,date_plan
from d1_assets import historical_predictions
from d1_weights import ARMS,derive
from d1_run import ROOT,execute,authorize,pending
from frozen_allocation import compare_csv
from h96_data import require,read
from h96_fit import DirectTCN
from runtime import canonical,write_json

def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected fail-closed")

def synthetic():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    days=fixture()
    rng=torch.get_rng_state().clone()
    npstate=np.random.get_state()
    w,table,perm,meta,score=derive(days,ROOT,fixture=True)
    require(torch.equal(rng,torch.get_rng_state()) and equal(npstate,np.random.get_state()),"SC RNG isolation")
    w2,t2,p2,m2,s2=derive(days,ROOT,fixture=True)
    require(table.equals(t2) and perm.equals(p2) and meta==m2 and equal(w,w2),"deterministic allocation")
    original=days.weather.copy()
    days.weather[263:,:,0]+=10000
    w3,t3,p3,m3,_=derive(days,ROOT,fixture=True)
    require(t3.equals(table) and p3.equals(perm) and m3==meta and equal(w,w3),"Train-only weights")
    days.weather[:]=original
    for a in ARMS:
        for seed in SEEDS:
            require(np.array_equal(date_plan(days,a,seed,52),date_plan(days,"A3",seed,52)),"natural flow")
    reject(lambda:historical_predictions(ROOT,"Final Test",days,days.domains["Cold-Val"]))
    config=dict(ca.TRAIN,steps=52)
    plan=dict(fixture=True,config=config,arms=list(ARMS),seeds=list(SEEDS))
    with tempfile.TemporaryDirectory(prefix="h96_d1_fixture_",dir=ROOT.parent) as name:
        temp=Path(name)
        # Fixed synthetic anchor weights; no A0/A3 optimizer updates.
        anchors={"A0":temp/"A0","A3":temp/"A3"}
        for arm in anchors:
            for seed in SEEDS:
                torch.manual_seed(seed)
                m=DirectTCN(15,16,True)
                folder=anchors[arm]/(f"S1-REF-S{seed}" if arm=="A0" else f"A3-S{seed}")
                folder.mkdir(parents=True)
                torch.save(dict(model=m.state_dict()),folder/"checkpoint.pt")
        candidate=temp/"weights.csv"
        table.to_csv(candidate,index=False,lineterminator="\r\n")
        compare_csv(candidate,table)
        bad=table.copy()
        bad.loc[0,"cold"]=9
        bad.to_csv(candidate,index=False)
        reject(lambda:compare_csv(candidate,table))
        bad=table.copy()
        bad.loc[0,"D1-T"]+=1e-7
        bad.to_csv(candidate,index=False)
        reject(lambda:compare_csv(candidate,table))
        template=temp/"pending.json"
        approval=temp/"approved.json"
        write_json(template,pending(plan))
        write_json(approval,dict(pending(plan),status="RESEARCHER_APPROVED_H96_CA_D1",
                                 researcher="fixture",approved_plan_sha256="tampered"))
        reject(lambda:authorize(plan,approval,template))
        write_json(approval,dict(pending(plan),status="RESEARCHER_APPROVED_H96_CA_D1",
                                 researcher="fixture",approved_plan_sha256=canonical(plan)))
        authorize(plan,approval,template)
        home=temp/"run"
        task="D1-C-S42"
        try:
            execute(days,w,score,meta,home,plan,anchors,interrupt=(task,49))
        except InterruptedError:
            pass
        else:
            raise AssertionError("interrupt missing")
        result,timing=execute(days,w,score,meta,home,plan,anchors,resume=True)
        ca.fit(days,w["D1-C"],temp/"continuous","D1-C",42,config,canonical(plan))
        a=torch.load(home/task/"checkpoint.pt",weights_only=False)
        b=torch.load(temp/"continuous/checkpoint.pt",weights_only=False)
        require(all(equal(a[k],b[k]) for k in ("model","optimizer","rng","binding","initial","trace","step")),
                "D1 exact recovery")
        unchanged,_=execute(days,w,score,meta,home,plan,anchors,resume=True)
        require(result==unchanged,"completed reuse")
        for domain in ("Cold-Val","Ordinary Val","Train Cold","Train high noncold"):
            f=home/"research_review"/(domain+"_POINTWISE.csv")
            require(f.exists(),"D1 full domain evaluation")
        frame=pd.read_csv(home/"research_review/PAIRED.csv",dtype={"seed":str})
        require(set(frame.contrast)>={f"{a}-{b}" for a in ARMS for b in ("A0","A3")} and
                set(frame.seed)=={"42","3407","mean"},"registered comparisons")
        gradient=pd.read_csv(home/"research_review/TARGET_GROUP_GRADIENTS.csv")
        updates=pd.read_csv(home/"research_review/TRAINING_MECHANISM.csv")
        require(len(gradient)==8*3*9 and len(updates)==8*52,"diagnostic cadence")
        require((home/"research_review/WEATHER_STATE_METRICS.csv").exists(),"Train-fixed weather diagnostics")
        independent=pd.read_csv(home/"research_review/POINTWISE_RECOMPUTATION.csv")
        require(len(independent)>=4*12*3*2 and (independent.status=="PASS").all(),"independent pointwise recomputation")
        proof=ROOT/"tests"
        proof.mkdir(exist_ok=True)
        for filename in ("COMPLETE.json","RUN_IDENTITY.json","research_review.zip"):
            shutil.copyfile(home/filename,proof/("SYNTHETIC_"+filename))
        for filename in ("TRAINING_MECHANISM.csv","TARGET_GROUP_GRADIENTS.csv","FIT_RECEIPTS.json"):
            shutil.copyfile(home/"research_review"/filename,proof/("SYNTHETIC_"+filename))
        badrec=read(home/task/"COMPLETE.json")
        write_json(home/task/"COMPLETE.json",dict(badrec,checkpoint_sha256="bad"))
        reject(lambda:ca.fit(days,w["D1-C"],home/task,"D1-C",42,config,canonical(plan)))
        per={k:r["seconds"]/config["steps"] for k,r in result["fits"].items()}
        return dict(status="PASS",fixture_steps=52,fit_count=8,anchor_refits=0,
                    gradient_rows=len(gradient),update_rows=len(updates),
                    exact_resume="model, Adam, RNG, complete losses and sampled gradients bitwise",
                    frozen_csv_discrete_float_rejection=True,approval_rejection=True,
                    final_test_blocked=True,SC_determinism_and_RNG_isolation=True,
                    train_only_allocation_mutation_test=True,completed_reuse=True,damaged_receipt_rejected=True,
                    domains_pointwise_metrics_archive="PASS",seconds_per_update=per,
                    projected_2000_seconds={k:v*2000 for k,v in per.items()},
                    projected_total_seconds=2000*sum(per.values()),**timing)
