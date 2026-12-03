import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import psutil

from assets import historical, predictions, verify_replay
from cold_weights import ARMS, SEEDS, calibrate, date_plan, sampling_audit
from h96_data import load, sha, read, require, project
from h96_fit import DirectTCN, CONFIG, digest, atomic_checkpoint, rng_state, restore_rng, predict
from h96_review import point_rows, metrics, csv_file
from runtime import canonical,write_json,lock
from frozen_allocation import validate as validate_allocation

ROOT=Path(__file__).resolve().parents[1]
FORMAL="CHIFENG_H96_COLD_AWARE_TRAINING_R2_FORMAL"
APPROVED="RESEARCHER_APPROVED_H96_COLD_AWARE_TRAINING"
PENDING="CA_APPROVAL_PENDING.json"
TRAIN={k:CONFIG[k] for k in ("steps","batch","width","lr","threads","checkpoint_every")}
TRAIN["gradient_diagnostic_every"]=50

def diagnostic_sampled(step,steps,every):
    require(every>0,"positive diagnostic interval")
    return step==1 or step%every==0 or step==steps

def a0_assets(days,assets):
    root=ROOT.parent/"CHIFENG_H96_COLD_STATE_R1_FORMAL_S1"
    production=ROOT.parent/"CHIFENG_H96_COLD_STATE_INTERACTION_PRODUCTION_READY_R1"
    completed=read(root/"COMPLETE.json")
    plan=read(root/"RUN_IDENTITY.json")
    require(canonical(plan["plan"])==completed["plan_sha256"]==plan["plan_sha256"]==
            "65d3dccf7469be5b48260ef772a1dcd35505a768a93bfbcedcd4b21d9c3b0f15","R1 identity")
    for n,h in plan["plan"]["source_hashes"].items():
        require(sha(production/n)==h,"R1 source")
    folder=root/"research_review"
    rec=read(folder/"COMPLETE.json")
    require(rec["fits"]==completed["fits"] and rec["plan_sha256"]==completed["plan_sha256"] and
            sha(root/"research_review.zip")==completed["archive_sha256"],"R1 archive")
    records={}
    for seed in SEEDS:
        key=f"S1-REF-S{seed}"
        r=completed["fits"][key]
        old=assets["CHIFENG_H96_DAYAHEAD_PILOT_FORMAL_V2"][f"H96-D-S{seed}"]
        require(r==read(root/key/"COMPLETE.json") and sha(root/key/"checkpoint.pt")==r["checkpoint_sha256"] and
                r["binding"]["sampler"]==old["binding"]["sampler"] and
                r["initialization"]==old["initialization"] and r["exposures"]==80000 and r["step"]==2000,
                "A0 model/sampling/initialization identity")
        records[str(seed)]=dict(receipt=r,checkpoint_sha256=r["checkpoint_sha256"])
    for name in ("Cold-Val_POINTWISE.csv","Ordinary Val_POINTWISE.csv"):
        require(sha(folder/name)==rec["files"][name],"A0 predictions")
    return root,dict(plan_sha256=completed["plan_sha256"],models=records,
                     pointwise={n:rec["files"][n] for n in ("Cold-Val_POINTWISE.csv","Ordinary Val_POINTWISE.csv")})

def compute_plan(assets,a0):
    files=[*sorted((ROOT/"src").glob("*.py")),ROOT/"RESEARCH_PROTOCOL.md",
           ROOT/"COLD_AWARE_CAUSAL_CONTRACT.csv",ROOT/"EXPERIMENT_MATRIX.csv",
           ROOT/"C_R_TRAIN_SEVERITY.csv",ROOT/"TRAIN_ONLY_WEIGHT_CALIBRATION.json",
           ROOT/"SAMPLING_AND_WEIGHT_AUDIT.csv"]
    return dict(config=TRAIN,experiments=list(ARMS),seeds=list(SEEDS),assets=assets,A0=a0,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},output=FORMAL,
                runtime=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                             pandas=pd.__version__),final_test="SEALED")

def pending(p):
    return dict(status="PENDING",researcher="",plan=p,plan_sha256=canonical(p),approved_plan_sha256="")

def authorize(p,approval,template_file=None):
    template=read(template_file or ROOT/PENDING)
    a=read(approval)
    require(template==pending(p),"frozen plan")
    who=a.get("researcher")
    require(isinstance(who,str) and who.strip() and a==dict(template,status=APPROVED,researcher=who,
                approved_plan_sha256=canonical(p)),"independent authorization")

def loss_terms(pred,truth,weights):
    day=(pred-truth).abs().mean((1,2))
    return (weights*day).mean(),day

def gradient_diagnostics(model,x,h,y,w,cold):
    pred=model(x,h)
    rows=[]
    # target-specific and cold/noncold gradient norms, same fixed batch denominator.
    for j in range(3):
        residual=(pred[...,j]-y[...,j]).abs().mean(1)
        for name,mask in (("all",torch.ones_like(cold)),("cold",cold),("other",~cold)):
            term=(residual*w*mask).mean()
            grads=torch.autograd.grad(term,tuple(model.parameters()),retain_graph=True,allow_unused=True)
            norm=sum(g.square().sum().item() for g in grads if g is not None)**.5
            rows.append(dict(target=j,group=name,gradient_norm=norm))
    return rows

def fit(days,weights,home,arm,seed,config,binding_hash,interrupt=None):
    dates=date_plan(days,arm,seed,config["steps"])
    binding=dict(plan=binding_hash,arm=arm,seed=seed,steps=config["steps"],sampler=digest(dates),
                 weights=hashlib.sha256(np.asarray(weights,dtype="<f8").tobytes()).hexdigest())
    marker=home/"COMPLETE.json"
    ckpt=home/"checkpoint.pt"
    if marker.exists():
        rec=read(marker)
        require(rec["binding"]==binding and rec["step"]==config["steps"] and
                sha(ckpt)==rec["checkpoint_sha256"],"completed fit identity")
        return rec
    home.mkdir(parents=True,exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model=DirectTCN(15,16,True)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["lr"])
    initial=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    start,trace,seconds=0,[],0.
    if ckpt.exists():
        state=torch.load(ckpt,map_location="cpu",weights_only=False)
        require(state["binding"]==binding and state["initial"]==initial,"checkpoint identity")
        start,trace,seconds=state["step"],state["trace"],state["seconds"]
        require(0<start<=config["steps"] and len(trace)==start,"sampler cursor")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    X,Y=torch.from_numpy(days.x),torch.from_numpy(days.y)
    W=torch.tensor(weights,dtype=torch.float32)
    begin=time.perf_counter()
    for step in range(start,config["steps"]):
        ids=dates[step]
        x,h,y,w=X[ids],Y[days.previous[ids]],Y[ids],W[ids]
        cold=torch.from_numpy(np.isin(ids,days.cold))
        optimizer.zero_grad(set_to_none=True)
        pred=model(x,h)
        total,unweighted=loss_terms(pred,y,w)
        require(torch.isfinite(total).item(),"finite loss")
        sampled=diagnostic_sampled(step+1,config["steps"],config["gradient_diagnostic_every"])
        grads=gradient_diagnostics(model,x,h,y,w,cold) if sampled else None
        total.backward()
        grad_norm=sum(p.grad.square().sum().item() for p in model.parameters() if p.grad is not None)**.5
        require(np.isfinite(grad_norm),"finite gradients")
        optimizer.step()
        cursor=step+1
        row=dict(step=cursor,loss=total.item(),unweighted=unweighted.mean().item(),
                 cold_count=int(cold.sum()),weight_sum=w.sum().item(),
                 cold_weight_sum=w[cold].sum().item(),other_weight_sum=w[~cold].sum().item(),
                 cold_loss=unweighted[cold].mean().item() if cold.any() else None,
                 other_loss=unweighted[~cold].mean().item() if (~cold).any() else None,
                 grad_norm=grad_norm,diagnostic_sampled=sampled,gradients=grads)
        trace.append(row)
        if cursor%config["checkpoint_every"]==0 or cursor==config["steps"] or cursor==interrupt:
            atomic_checkpoint(ckpt,dict(binding=binding,model=model.state_dict(),optimizer=optimizer.state_dict(),
                      rng=rng_state(),step=cursor,trace=trace,seconds=seconds+time.perf_counter()-begin,initial=initial))
        if cursor==interrupt:
            raise InterruptedError("fixture interruption")
    state=torch.load(ckpt,map_location="cpu",weights_only=False)
    exposure=np.bincount(dates.ravel(),minlength=len(days.dates))
    rec=dict(binding=binding,step=config["steps"],checkpoint_sha256=sha(ckpt),initial=initial,
             seconds=state["seconds"],parameters=sum(p.numel() for p in model.parameters()),
             exposures=int(exposure.sum()),cold_exposures=int(exposure[days.cold].sum()),
             date_exposures=exposure.tolist(),weighted_exposure=float(np.dot(exposure,weights)))
    write_json(marker,rec)
    return rec

def domains(days,score,threshold):
    d=dict(days.domains)
    d["Train Cold"]=days.cold
    ids=days.history_train
    d["Train high noncold"]=ids[(score[ids]>=threshold)&~np.isin(ids,days.cold)]
    ids=days.domains["Ordinary Val"]
    d["Ordinary high severity"]=ids[score[ids]>=threshold]
    return {k:v for k,v in d.items() if k!="Train" and len(v)}

def contrasts(rows):
    frame=pd.DataFrame(rows)
    f=frame[frame.view=="phys"]
    base=f[f.method=="A0"]
    out=[]
    for a,b in (("A1","A0"),("A2","A0"),("A2","A1"),("A3","A2"),("A3","A0")):
        x=f[f.method==a].merge(f[f.method==b],on=["domain","seed","group","target"],suffixes=("_a","_b"),validate="one_to_one")
        for _,r in x.iterrows():
            row={k:r[k] for k in ("domain","seed","group","target")}
            row["contrast"]=a+"-"+b
            for k in ("mae","normalized_mae","rmse","bias","energy_mae","peak_mae","ramp_delta_mae"):
                row[k+"_delta"]=r[k+"_a"]-r[k+"_b"]
            row["relative_normalized_mae_delta"]=(r["normalized_mae_a"]-r["normalized_mae_b"])/r["normalized_mae_b"] if r["normalized_mae_b"] else np.nan
            out.append(row)
    result=pd.DataFrame(out)
    groups=["domain","group","target","contrast"]
    avg=result.groupby(groups,dropna=False).mean(numeric_only=True).reset_index()
    avg["seed"]="mean"
    return pd.concat((result,avg),ignore_index=True)

def evaluate(days,weights,score,calibration,home,plan_,fits,a0root):
    folder=home/"research_review"
    folder.mkdir(exist_ok=True)
    marker=folder/"COMPLETE.json"
    if marker.exists():
        rec=read(marker)
        require(rec["plan"]==canonical(plan_) and rec["fits"]==fits and
                rec["files"]=={p.name:sha(p) for p in folder.iterdir() if p!=marker},"evaluation receipt")
    else:
        rows=[]
        for domain,ids in domains(days,score,calibration["high_severity_threshold"]).items():
            predicted={}
            for seed in SEEDS:
                if a0root and domain in ("Cold-Val","Ordinary Val"):
                    p=a0root/"research_review"/(domain+"_POINTWISE.csv")
                    predicted.update(predictions(p,{"S1-REF":"A0"},days,ids))
                else:
                    place=a0root/f"S1-REF-S{seed}" if a0root else home/f"A0-S{seed}"
                    raw=predict(days,place/"checkpoint.pt",True,CONFIG,ids)
                    predicted["A0",seed]=(raw,project(raw,days.night[ids]))
                for arm in ARMS:
                    raw=predict(days,home/f"{arm}-S{seed}"/"checkpoint.pt",True,CONFIG,ids)
                    predicted[arm,seed]=(raw,project(raw,days.night[ids]))
            csv_file(folder/(domain+"_POINTWISE.csv"),point_rows(days,domain,ids,predicted))
            rows.extend(metrics(days,domain,ids,predicted))
        csv_file(folder/"METRICS.csv",rows)
        frame=pd.DataFrame(rows)
        keys=["domain","method","view","group","target"]
        means=frame.groupby(keys,dropna=False).mean(numeric_only=True).reset_index()
        means["seed"]="mean"
        means.to_csv(folder/"TWO_SEED_MEAN_METRICS.csv",index=False)
        domain=frame[(frame.view=="phys")&(frame.group=="all")]
        joined=domain[domain.domain=="Cold-Val"].merge(domain[domain.domain=="Train Cold"],
                  on=["method","seed","target"],suffixes=("_coldval","_traincold"))
        joined["coldval_minus_traincold_nmae"]=joined.normalized_mae_coldval-joined.normalized_mae_traincold
        joined.to_csv(folder/"TRAIN_COLD_TO_COLDVAL_GAPS.csv",index=False)
        contrasts(rows).to_csv(folder/"PAIRED.csv",index=False)
        loss_rows=[]
        gradient_rows=[]
        for key,r in fits.items():
            state=torch.load(home/key/"checkpoint.pt",map_location="cpu",weights_only=False)
            for row in state["trace"]:
                loss_rows.append(dict(task=key,**{k:v for k,v in row.items() if k!="gradients"}))
                if row["diagnostic_sampled"]:
                    gradient_rows.extend(dict(task=key,step=row["step"],**g) for g in row["gradients"])
        csv_file(folder/"TRAINING_MECHANISM.csv",loss_rows)
        csv_file(folder/"TARGET_GROUP_GRADIENTS.csv",gradient_rows)
        table=sampling_audit(days,weights,plan_["config"]["steps"])
        table.to_csv(folder/"ACTUAL_EXPOSURE_PLANS.csv",index=False)
        write_json(folder/"WEIGHT_CALIBRATION.json",calibration)
        write_json(folder/"FIT_RECEIPTS.json",fits)
        pd.DataFrame(rows).query("view == 'phys' and group == 'all'").to_csv(folder/"DOMAIN_SUMMARY.csv",index=False)
        (folder/"START_HERE.md").write_text("Compare A1/A2/A3 against A0 by seed in PAIRED.csv. Inspect Cold-Val first, Ordinary Val cost, then Train Cold fitting. A3 vs A2 is a supervision policy comparison. All results are exploratory development evidence. TRAINING_MECHANISM.csv records every update (12000 rows). diagnostic_sampled marks measured grouped gradients at step 1, each 50 steps and the final step. TARGET_GROUP_GRADIENTS.csv contains only those measured times (2214 rows for six 2000-step fits). Unmeasured gradients are absent, not zero.\n",encoding="utf8")
        write_json(folder/"RUN_IDENTITY.json",plan_)
        (folder/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(folder.iterdir())
                                           if p.name!="SHA256SUMS.txt"),encoding="utf8")
        write_json(marker,dict(plan=canonical(plan_),fits=fits,files={p.name:sha(p) for p in folder.iterdir() if p!=marker}))
    archive=home/"research_review.zip"
    if not archive.exists():
        tmp=archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for p in folder.iterdir():
                z.write(p,p.name)
        os.replace(tmp,archive)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and set(z.namelist())=={p.name for p in folder.iterdir()} and
                all(z.read(p.name)==p.read_bytes() for p in folder.iterdir()),"archive integrity")
    return sha(archive)

def execute(days,weights,score,calibration,home,plan_,a0root=None,resume=False,interrupt=None):
    require(a0root is not None or plan_.get("fixture") is True,"formal A0 source")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    home.mkdir(parents=True,exist_ok=True)
    binding=canonical(plan_)
    with lock(home):
        marker=home/"RUN_IDENTITY.json"
        if marker.exists():
            require(resume and read(marker)==plan_,"resume identity")
        else:
            require(not resume and all(p.name==".run.lock" for p in home.iterdir()),"occupied output")
            write_json(marker,plan_)
        fits={}
        if a0root is None:
            for seed in SEEDS:
                fit(days,weights["A0"],home/f"A0-S{seed}","A0",seed,plan_["config"],binding)
        for arm in ARMS:
            for seed in SEEDS:
                key=f"{arm}-S{seed}"
                print(key,flush=True)
                fits[key]=fit(days,weights[arm],home/key,arm,seed,plan_["config"],binding,
                              interrupt[1] if interrupt and interrupt[0]==key else None)
        for seed in SEEDS:
            require(len({r["initial"] for r in fits.values() if r["binding"]["seed"]==seed})==1,"paired initialization")
        archive=evaluate(days,weights,score,calibration,home,plan_,fits,a0root)
        completed=dict(status="COMPLETE",fits=fits,plan_sha256=binding,archive_sha256=archive)
        if (home/"COMPLETE.json").exists():
            require(read(home/"COMPLETE.json")==completed,"completed run drift")
        else:
            write_json(home/"COMPLETE.json",completed)
        return completed

def check_output(plan_,days,weights,resume):
    home=ROOT.parent/FORMAL
    if not home.exists():
        require(not resume,"resume requested but no formal output exists")
        return "ABSENT"
    require(resume,"formal output exists; inspect and explicitly use --resume")
    require(read(home/"RUN_IDENTITY.json")==plan_,"formal output identity")
    binding_hash=canonical(plan_)
    for arm in ARMS:
        for seed in SEEDS:
            place=home/f"{arm}-S{seed}"
            dates=date_plan(days,arm,seed,plan_["config"]["steps"])
            binding=dict(plan=binding_hash,arm=arm,seed=seed,steps=plan_["config"]["steps"],sampler=digest(dates),
                         weights=hashlib.sha256(np.asarray(weights[arm],dtype="<f8").tobytes()).hexdigest())
            marker,ckpt=place/"COMPLETE.json",place/"checkpoint.pt"
            if marker.exists():
                receipt=read(marker)
                require(receipt["binding"]==binding and receipt["step"]==plan_["config"]["steps"] and
                        sha(ckpt)==receipt["checkpoint_sha256"],"existing completion identity")
            elif ckpt.exists():
                state=torch.load(ckpt,map_location="cpu",weights_only=False)
                require(state["binding"]==binding and 0<state["step"]<=plan_["config"]["steps"] and
                        len(state["trace"])==state["step"],"existing checkpoint identity")
            elif place.exists():
                require(not any(place.iterdir()),"unrecognized incomplete fit output")
    return "RESUME_IDENTITY_PASS"

def training_preflight(days,assets,paths,a0root,a0,weights,table,audit,calibration,approval=None,resume=False):
    # The same complete read-only validation is called by both preflight and run.
    from acceptance import real_checks
    allocation=validate_allocation(ROOT,table,audit,calibration)
    evidence=real_checks(days,assets,paths,a0root,a0,weights,audit)
    require(evidence==read(ROOT/"REAL_PREFLIGHT.json"),"preflight data identity drift")
    plan_=compute_plan(assets,a0)
    require(read(ROOT/PENDING)==pending(plan_),"frozen plan/source/config identity")
    if approval is not None:
        authorize(plan_,approval)
    output=check_output(plan_,days,weights,resume)
    conflicts=[]
    for process in psutil.process_iter(["pid","name"]):
        if process.pid==os.getpid() or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            command=process.cmdline()
            if "run" in command and any("ca.py" in word.lower() for word in command) and (
                    Path(process.cwd()).resolve()==ROOT.resolve() or any(str(ROOT).lower() in word.lower() for word in command)):
                conflicts.append(process.pid)
        except psutil.NoSuchProcess:
            continue
    require(not conflicts,f"conflicting production processes {conflicts}")
    return plan_,dict(status="PASS",root=str(ROOT),python_executable=os.sys.executable,
                      frozen_supervision_allocation=allocation,real_asset_checks="PASS",
                      frozen_plan_sha256=canonical(plan_),approval="PASS" if approval is not None else "NOT_REQUESTED",
                      output=output,conflicting_processes=conflicts,final_test="SEALED")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["prepare","preflight","synthetic","run"])
    parser.add_argument("--approval",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.command=="synthetic":
        from acceptance import synthetic
        write_json(ROOT/"SYNTHETIC_END_TO_END_ACCEPTANCE.json",synthetic(ROOT))
        return
    torch.set_num_threads(2)
    days,ids=load(ROOT)
    assets,paths=historical(ROOT,days,ids)
    a0root,a0=a0_assets(days,assets)
    weights,table,calibration,score=calibrate(days)
    audit=sampling_audit(days,weights)
    if args.command=="prepare":
        from acceptance import real_checks
        validate_allocation(ROOT,table,audit,calibration)
        evidence=real_checks(days,assets,paths,a0root,a0,weights,audit)
        write_json(ROOT/"REAL_PREFLIGHT.json",evidence)
        p=compute_plan(assets,a0)
        with (ROOT/PENDING).open("x",encoding="utf8") as f:
            json.dump(pending(p),f,indent=2)
        return
    if args.command=="run":
        require(args.approval is not None,"approval is required")
    p,evidence=training_preflight(days,assets,paths,a0root,a0,weights,table,audit,calibration,args.approval,args.resume)
    print(json.dumps(evidence,ensure_ascii=False,indent=2),flush=True)
    if args.command=="preflight":
        return
    execute(days,weights,score,calibration,ROOT.parent/FORMAL,p,a0root,args.resume)

if __name__=="__main__":
    main()
