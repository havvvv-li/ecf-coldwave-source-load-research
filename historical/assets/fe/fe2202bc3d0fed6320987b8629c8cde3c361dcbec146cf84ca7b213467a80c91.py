import importlib.util
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import zipfile

import numpy as np
import torch

import ca
from acceptance import fixture,equal
from cold_weights import ARMS,SEEDS,calibrate,date_plan,sampling_audit
from h96_data import require,read,sha
from runtime import write_json

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/"CHIFENG_H96_COLD_AWARE_TRAINING_PRODUCTION_READY"
CORE=("loss","unweighted","cold_count","weight_sum","cold_weight_sum","other_weight_sum",
      "cold_loss","other_loss","grad_norm","step")

def legacy():
    require(sha(OLD.with_suffix(".zip"))=="b4797f015ac3e34d0d59887e64dcbdbf77efcf8882b1a02e0d1645f782639644",
            "legacy ZIP identity")
    for line in (OLD/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        h,n=line.split("  ",1)
        require(sha(OLD/n)==h,"legacy frozen source "+n)
    spec=importlib.util.spec_from_file_location("ca_legacy_reference",OLD/"src/ca.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_state(home):
    return torch.load(home/"checkpoint.pt",map_location="cpu",weights_only=False)

def state_equal(old,new):
    for k in ("model","optimizer","rng","step","initial"):
        require(equal(old[k],new[k]),"bitwise "+k)
    require(len(old["trace"])==len(new["trace"]),"full trajectory length")
    for a,b in zip(old["trace"],new["trace"]):
        require(all(equal(a[k],b[k]) for k in CORE),"per-step core loss and gradient norm")
        if b["diagnostic_sampled"]:
            require(equal(a["gradients"],b["gradients"]),"common-step grouped gradients")
        else:
            require(b["gradients"] is None,"missing observation")
    for k in ("arm","seed","steps","sampler","weights"):
        require(old["binding"][k]==new["binding"][k],"training binding "+k)

def timed_fit(module,days,weights,home,arm,seed,config,no_diagnostics=False):
    timing=dict(checkpoint_seconds=0.,checkpoint_calls=0,diagnostic_seconds=0.,diagnostic_calls=0)
    atomic=module.atomic_checkpoint
    diag=module.gradient_diagnostics
    def save(path,state):
        begin=time.perf_counter()
        result=atomic(path,state)
        timing["checkpoint_seconds"]+=time.perf_counter()-begin
        timing["checkpoint_calls"]+=1
        return result
    def diagnose(*args):
        begin=time.perf_counter()
        result=diag(*args)
        timing["diagnostic_seconds"]+=time.perf_counter()-begin
        timing["diagnostic_calls"]+=1
        return result
    begin=time.perf_counter()
    with patch.object(module,"atomic_checkpoint",save),patch.object(module,"gradient_diagnostics",diagnose):
        if no_diagnostics:
            with patch.object(module,"diagnostic_sampled",return_value=False):
                rec=module.fit(days,weights,home,arm,seed,config,"synthetic-performance")
        else:
            rec=module.fit(days,weights,home,arm,seed,config,"synthetic-performance")
    timing["wall_seconds"]=time.perf_counter()-begin
    timing["loop_seconds"]=rec["seconds"]
    timing["milliseconds_per_update"]=rec["seconds"]*1000/config["steps"]
    timing["projected_2000_seconds"]=rec["seconds"]*2000/config["steps"]
    timing["loop_excluding_checkpoint_ms"]=(rec["seconds"]-timing["checkpoint_seconds"])*1000/config["steps"]
    return timing

def run():
    old=legacy()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    days=fixture()
    weights,table,calibration,score=calibrate(days)
    config=dict(ca.TRAIN,steps=55)
    require(len([s for s in range(1,2001) if ca.diagnostic_sampled(s,2000,50)])==41,"formal sample schedule")
    # Warm up the exact model/operators before collecting wall time.
    torch.manual_seed(42)
    model=ca.DirectTCN(15,16,True)
    require(not any(isinstance(m,(torch.nn.Dropout,torch.nn.modules.batchnorm._BatchNorm))
                    for m in model.modules()),"deterministic forward architecture")
    ids=date_plan(days,"A2",42,1)[0]
    x=torch.from_numpy(days.x[ids])
    y=torch.from_numpy(days.y[ids])
    h=torch.from_numpy(days.history(ids))
    w=torch.tensor(weights["A2"][ids],dtype=torch.float32)
    cold=torch.from_numpy(np.isin(ids,days.cold))
    optimizer=torch.optim.Adam(model.parameters(),lr=config["lr"])
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        ca.loss_terms(model(x,h),y,w)[0].backward()
        optimizer.step()
    rng_before=ca.rng_state()
    state_before={k:v.clone() for k,v in model.state_dict().items()}
    gradients_before=[None if p.grad is None else p.grad.clone() for p in model.parameters()]
    ca.gradient_diagnostics(model,x,h,y,w,cold)
    require(equal(rng_before,ca.rng_state()) and equal(state_before,model.state_dict()) and
            equal(gradients_before,[p.grad for p in model.parameters()]),"diagnostic side effects")
    timing_rows=[]
    pairs=[]
    with tempfile.TemporaryDirectory(prefix="h96_ca_r1_equivalence_",dir=ROOT.parent) as folder:
        folder=Path(folder)
        for arm in ARMS:
            for seed in SEEDS:
                print("Compare",arm,seed,flush=True)
                key=f"{arm}-S{seed}"
                places={label:folder/label/key for label in ("old","sparse","none","resumed")}
                measurements={}
                # Reverse method timing order on alternate seed to reduce order bias.
                order=("old","sparse","none") if seed==42 else ("none","sparse","old")
                for label in order:
                    module=old if label=="old" else ca
                    measurements[label]=timed_fit(module,days,weights[arm],places[label],arm,seed,config,
                                                   no_diagnostics=label=="none")
                prior,current=load_state(places["old"]),load_state(places["sparse"])
                state_equal(prior,current)
                none=load_state(places["none"])
                for k in ("model","optimizer","rng","initial"):
                    require(equal(current[k],none[k]),"normal-update equivalence "+k)
                require(all(all(equal(a[k],b[k]) for k in CORE) for a,b in zip(current["trace"],none["trace"])),
                        "normal-update trajectory")
                # Persist and stop immediately before the first periodic diagnostic.
                try:
                    ca.fit(days,weights[arm],places["resumed"],arm,seed,config,"synthetic-performance",interrupt=49)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("interruption")
                ca.fit(days,weights[arm],places["resumed"],arm,seed,config,"synthetic-performance")
                resumed=load_state(places["resumed"])
                for k in ("binding","model","optimizer","rng","initial","step","trace"):
                    require(equal(current[k],resumed[k]),"R1 resume "+k)
                a,b=ca.DirectTCN(15,16,True),ca.DirectTCN(15,16,True)
                a.load_state_dict(prior["model"])
                b.load_state_dict(current["model"])
                with torch.inference_mode():
                    require(torch.equal(a(x,h),b(x,h)),"paired prediction")
                sampled=[row["step"] for row in current["trace"] if row["diagnostic_sampled"]]
                require(sampled==[1,50,55],"boundary and final diagnostics")
                pairs.append(dict(task=key,status="BITWISE PASS",steps=config["steps"],diagnostic_steps=sampled,
                                  sampler=current["binding"]["sampler"],initial_hash=current["initial"]))
                timing_rows.extend(dict(task=key,mode=label,steps=config["steps"],**m)
                                   for label,m in measurements.items())
        # Measure frozen-size synthetic evaluation/export and ZIP separately with six trained R1 tasks.
        home=folder/"sparse"
        plan=dict(fixture=True,config=config,experiments=list(ARMS),seeds=list(SEEDS))
        fits={f"{a}-S{s}":read(home/f"{a}-S{s}"/"COMPLETE.json") for a in ARMS for s in SEEDS}
        for seed in SEEDS:
            ca.fit(days,weights["A0"],home/f"A0-S{seed}","A0",seed,config,"fixture-anchor")
        # Use production evaluator, substitute only its archive wrapper to isolate ZIP cost.
        real_zip=ca.zipfile.ZipFile
        zip_seconds=[0.]
        class TimedZip:
            def __init__(self,*args,**kwargs):
                self.args,self.kwargs=args,kwargs
            def __enter__(self):
                self.start=time.perf_counter()
                self.inner=real_zip(*self.args,**self.kwargs)
                return self.inner.__enter__()
            def __exit__(self,*exc):
                try:
                    return self.inner.__exit__(*exc)
                finally:
                    zip_seconds[0]+=time.perf_counter()-self.start
        start=time.perf_counter()
        with patch.object(ca.zipfile,"ZipFile",TimedZip):
            ca.evaluate(days,weights,score,calibration,home,plan,fits,None)
        total=time.perf_counter()-start
        evaluation=dict(scope="full 68-day Ordinary Val, 3-day Cold-Val, Train Cold, fixed severity groups",
                        synthetic_data=True,total_evaluation_export_and_zip_seconds=total,
                        zip_write_and_verify_seconds=zip_seconds[0],
                        inference_metrics_csv_seconds=total-zip_seconds[0])
    import pandas as pd
    pd.DataFrame(timing_rows).to_csv(ROOT/"CPU_BENCHMARK.csv",index=False)
    result=dict(status="PASS",legacy_source_sha256=sha(OLD/"src/ca.py"),pairs=pairs,
                comparisons="all 6 tasks, 55 steps, old every-step vs R1 sparse; interrupted at 49 and resumed",
                equality="bitwise model, Adam, RNG, initialization, per-step losses and update gradient norms, predictions, common diagnostics",
                diagnostic_side_effects="no model/buffer/parameter .grad or Python/NumPy/Torch RNG changes",
                normal_update_without_diagnostics="same bitwise results",performance=timing_rows,evaluation=evaluation)
    write_json(ROOT/"TRAINING_EQUIVALENCE.json",result)
    print("EQUIVALENCE AND BENCHMARK PASS",flush=True)

if __name__=="__main__":
    run()
