import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from assets import predictions, verify_replay
from cold_weights import ARMS, SEEDS, calibrate, date_plan, sampling_audit, sampler
from h96_data import Days, require, read
from h96_fit import DirectTCN, CONFIG, digest, predict
from runtime import write_json,canonical
from ca import fit,execute,loss_terms,diagnostic_sampled

def fixture():
    rng=np.random.default_rng(155)
    dates=np.arange("2022-01-01","2022-12-01",dtype="datetime64[D]")
    n=len(dates)
    alt=np.broadcast_to(np.sin(np.arange(96)*np.pi/48)*30,(n,96))
    night=alt<=-3
    weather=rng.normal(size=(n,24,8))
    weather[...,0]+=np.cos(np.arange(n)[:,None]*np.pi/165)*18
    power=rng.uniform(.1,1,(n,96,3))*[2500,700,1200]
    power[...,1]=np.where(night,0,power[...,1])
    cold=np.array([9,32,42,43,44,45,46,47,49])
    return Days(dates,weather,power,night,alt,{"Train":np.arange(263),"Ordinary Val":np.arange(263,331),
               "Cold-Val":np.arange(331,334)},cold,np.repeat(power[cold,None],4,1),np.arange(4))

def equal(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return np.array_equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def real_checks(days,assets,paths,a0root,a0,weights,audit):
    rows=verify_replay(a0root,days,paths)
    # verify_replay locates V2 through root.parent. a0root shares the runs parent.
    replay=[]
    for domain in ("Cold-Val","Ordinary Val"):
        ids=days.domains[domain]
        p=predictions(a0root/"research_review"/(domain+"_POINTWISE.csv"),{"S1-REF":"A0"},days,ids)
        for seed in SEEDS:
            raw=predict(days,a0root/f"S1-REF-S{seed}"/"checkpoint.pt",True,CONFIG,ids)
            require(np.allclose(raw,p["A0",seed][0],rtol=0,atol=1e-8),"A0 replay")
            replay.append(dict(domain=domain,seed=seed,max_delta=float(np.abs(raw-p["A0",seed][0]).max()),
                               normalized_mae=float(np.mean(np.abs(p["A0",seed][1]-days.power[ids])/days.span))))
    for seed in SEEDS:
        base=date_plan(days,"A0",seed,2000)
        original=sampler(days,seed,2000)
        require(digest(base)==digest(*original),"natural sampler identity")
        for arm in ARMS:
            values=audit[(audit.arm==arm)&(audit.seed==seed)]
            require(values.exposures.sum()==80000,"exposure")
            if arm=="A1":
                require(values.forced_cold_exposures.sum()==12000 and
                        values[values.cold==1].forced_cold_exposures.min()>=1333,"cold balance")
    return dict(status="PASS",A0=a0,replay=replay,V2_replay=rows,
                asset_bindings=assets,domains={k:len(v) for k,v in days.domains.items()},
                legal_train=len(days.history_train),train_cold=list(map(str,days.dates[days.cold])),
                sampling_totals=audit.groupby(["arm","seed"]).agg(
                    exposures=("exposures","sum")).reset_index().to_dict("records"),
                actual_cold_exposures=[{**dict(arm=a,seed=int(s)), "cold_exposures":int(g.exposures.sum()),
                                "cold_fraction":float(g.exposures.sum()/80000)}
                               for (a,s),g in audit[audit.cold==1].groupby(["arm","seed"])],
                parameters=5267,last_timestamp="2022-11-30T23:45",final_test="SEALED")

def synthetic(root):
    torch.set_num_threads(2)
    days=fixture()
    weights,table,calibration,score=calibrate(days)
    p=calibration["p"]
    q=calibration["q"]
    require(abs(calibration["ESS_target"]-.61256)<.0001 and abs(q-(.15+.85*p))<1e-14,"analytical weights")
    # Train-only calibration cannot react to evaluation weather.
    original=days.weather.copy()
    days.weather[263:,:,0]+=500
    w2,t2,c2,_=calibrate(days)
    require(calibration==c2 and table.equals(t2) and equal(weights,w2),"Train-only weights")
    days.weather[:]=original
    for seed in SEEDS:
        baseline=date_plan(days,"A0",seed,2000)
        for arm in ARMS:
            sequence=date_plan(days,arm,seed,2000)
            require(np.array_equal(sequence[:,:34],baseline[:,:34]) if arm=="A1" else
                    np.array_equal(sequence,baseline),"sampling identity")
    config=dict(steps=52,batch=40,width=16,lr=.001,threads=2,checkpoint_every=50,
                gradient_diagnostic_every=50)
    truth=torch.zeros(2,96,3)
    pred=torch.stack((torch.ones(96,3),torch.ones(96,3)*3)).requires_grad_()
    value,_=loss_terms(pred,truth,torch.tensor([2.,.5]))
    require(value.item()==1.75,"sample weight applied before batch mean")
    require(loss_terms(pred,truth,torch.ones(2))[0].item()==pred.abs().mean().item(),"uniform loss identity")
    with tempfile.TemporaryDirectory(prefix="h96_ca_fixture_",dir=root.parent) as name:
        folder=Path(name)
        home=folder/"run"
        plan=dict(fixture=True,config=config,experiments=list(ARMS),seeds=list(SEEDS))
        from ca import pending,authorize,APPROVED
        template=folder/"pending.json"
        approval=folder/"approved.json"
        write_json(template,pending(plan))
        write_json(approval,dict(pending(plan),status=APPROVED,researcher="synthetic",approved_plan_sha256="bad"))
        try:
            authorize(plan,approval,template)
        except ValueError:
            pass
        else:
            raise AssertionError("bad approval")
        write_json(approval,dict(pending(plan),status=APPROVED,researcher="synthetic",approved_plan_sha256=canonical(plan)))
        authorize(plan,approval,template)
        task="A2-S42"
        try:
            execute(days,weights,score,calibration,home,plan,interrupt=(task,49))
        except InterruptedError:
            pass
        else:
            raise AssertionError("interruption")
        final=execute(days,weights,score,calibration,home,plan,resume=True)
        fit(days,weights["A2"],folder/"uninterrupted","A2",42,config,canonical(plan))
        actual=torch.load(home/task/"checkpoint.pt",weights_only=False)
        full=torch.load(folder/"uninterrupted/checkpoint.pt",weights_only=False)
        require(all(equal(actual[k],full[k]) for k in ("binding","step","model","optimizer","rng","trace")),"bitwise recovery")
        require(execute(days,weights,score,calibration,home,plan,resume=True)==final,"repeat execution")
        for domain in ("Cold-Val","Ordinary Val","Train Cold","Train high noncold"):
            f=home/"research_review"/(domain+"_POINTWISE.csv")
            require(f.exists(),"domain pointwise")
        paired=pd.read_csv(home/"research_review/PAIRED.csv",dtype={"seed":str})
        require(set(paired.contrast)=={"A1-A0","A2-A0","A2-A1","A3-A2","A3-A0"} and
                set(paired.seed)=={"42","3407","mean"},"contrasts")
        stats=pd.read_csv(home/"research_review/TARGET_GROUP_GRADIENTS.csv")
        sampled_steps=[s for s in range(1,config["steps"]+1)
                       if diagnostic_sampled(s,config["steps"],config["gradient_diagnostic_every"])]
        require(len(stats)==6*len(sampled_steps)*9 and np.isfinite(stats.gradient_norm).all() and
                set(stats.step)==set(sampled_steps),"gradient records")
        trajectory=pd.read_csv(home/"research_review/TRAINING_MECHANISM.csv")
        require(len(trajectory)==6*config["steps"] and
                trajectory.diagnostic_sampled.sum()==6*len(sampled_steps),"complete trajectory")
        for key in final["fits"]:
            state=torch.load(home/key/"checkpoint.pt",weights_only=False)
            require(all((r["gradients"] is not None)==r["diagnostic_sampled"] and
                        (r["diagnostic_sampled"] or r["gradients"] is None) for r in state["trace"]),
                    "unmeasured grouped gradients absent")
        weighted=actual["trace"]
        require(all(abs(x["weight_sum"]-x["cold_weight_sum"]-x["other_weight_sum"])<1e-4 for x in weighted),
                "batch mass")
        damage=read(home/task/"COMPLETE.json")
        write_json(home/task/"COMPLETE.json",dict(damage,checkpoint_sha256="damaged"))
        try:
            fit(days,weights["A2"],home/task,"A2",42,config,canonical(plan))
        except ValueError:
            pass
        else:
            raise AssertionError("damaged receipt accepted")
        timing={k:r["seconds"]/config["steps"] for k,r in final["fits"].items()}
        check_initial={r["initial"] for k,r in final["fits"].items() if k.endswith("S42")}
        require(len(check_initial)==1,"same initialization")
        return dict(status="PASS",synthetic_steps=config["steps"],diagnostic_steps=sampled_steps,
                    expected_formal_training_rows=12000,expected_formal_gradient_rows=2214,
                    new_fits=6,fixture_anchor_fits=2,
                    exact_resume="model, Adam, RNG, sampler and loss trace bitwise equal",
                    weighted_objective_checked=True,train_only_weather_mutation_test=True,
                    paired_sampling_checked=True,parameter_count=5267,initialization_checked=True,
                    completed_repeat_verified=True,damaged_completion_rejected=True,approval_tamper_rejected=True,
                    domains_and_pointwise_and_archive="PASS",gradient_rows=len(stats),
                    seconds_per_update=timing,projected_2000_seconds={k:t*2000 for k,t in timing.items()},
                    projected_total_fit_seconds=2000*sum(timing.values()))
