import argparse
import hashlib
import os
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import psutil
import torch

import ca
from cold_weights import SEEDS,date_plan,calibrate
from h96_data import load,read,sha,require,project
from h96_fit import digest,predict,CONFIG,DirectTCN,rng_state,restore_rng
from h96_review import point_rows,metrics,csv_file
from frozen_allocation import compare_csv,compare_json
from runtime import canonical,write_json,lock
from d1_weights import ARMS,derive
from d1_assets import locate,historical_predictions,replay_anchors
from d1_diagnostics import state_metrics,monthly_weights
from pointwise_audit import recompute

ROOT=Path(__file__).resolve().parents[1]
FORMAL="CHIFENG_H96_CA_D1_FORMAL"
PENDING="D1_APPROVAL_PENDING.json"
APPROVED="RESEARCHER_APPROVED_H96_CA_D1"

def sampling(days):
    return pd.DataFrame([dict(arm=a,seed=s,exposures=80000,plan_sha256=digest(date_plan(days,a,s,2000)),
                       original_A3_plan=digest(date_plan(days,"A3",s,2000))) for a in ARMS for s in SEEDS])

def frozen_weights(days):
    pre=read(ROOT/"PREREGISTRATION_FREEZE.json")
    require(pre["status"]=="PASS" and all(sha(ROOT/n)==h for n,h in pre["files"].items()),"preregistered weights or scheme")
    w,table,perm,meta,score=derive(days,ROOT)
    compare_csv(ROOT/"D1_FROZEN_WEIGHTS.csv",table)
    compare_csv(ROOT/"D1_SEASON_CONTROL_PERMUTATION.csv",perm)
    compare_json(meta,read(ROOT/"D1_TCR_COMPONENT_CALIBRATION.json"))
    compare_csv(ROOT/"D1_SAMPLING_IDENTITY.csv",sampling(days))
    require(meta["status"]=="PASS","SC effectiveness")
    return w,table,perm,meta,score

def make_plan(identity):
    names=["RESEARCH_PROTOCOL.md","D1_PREREGISTRATION.md","D1_EXPERIMENT_MATRIX.csv","D1_CAUSAL_CONTRACT.csv",
           "PREREGISTRATION_FREEZE.json","D1_FROZEN_WEIGHTS.csv","D1_TCR_COMPONENT_CALIBRATION.json",
           "D1_SEASON_CONTROL_PERMUTATION.csv","D1_SAMPLING_IDENTITY.csv"]
    files=[*sorted((ROOT/"src").glob("*.py")),*[ROOT/n for n in names]]
    return dict(config=ca.TRAIN,arms=list(ARMS),seeds=list(SEEDS),assets=identity,output=FORMAL,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                runtime=dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                             pandas=pd.__version__),final_test="SEALED")

def pending(plan):
    return dict(status="PENDING",researcher="",plan=plan,plan_sha256=canonical(plan),approved_plan_sha256="")

def authorize(plan,approval,template):
    p,a=read(template),read(approval)
    require(p==pending(plan),"frozen D1 plan")
    who=a.get("researcher")
    require(isinstance(who,str) and who.strip() and
            a==dict(p,status=APPROVED,researcher=who,approved_plan_sha256=canonical(plan)),"D1 approval")

def output_check(plan,days,weights,resume):
    home=ROOT.parent/FORMAL
    if not home.exists():
        require(not resume,"no D1 output to resume")
        return "ABSENT"
    require(resume and read(home/"RUN_IDENTITY.json")==plan,"D1 resume plan")
    for arm in ARMS:
        for seed in SEEDS:
            place=home/f"{arm}-S{seed}"
            rec=place/"COMPLETE.json"
            if rec.exists():
                ca.fit(days,weights[arm],place,arm,seed,plan["config"],canonical(plan))
            elif (place/"checkpoint.pt").exists():
                state=torch.load(place/"checkpoint.pt",weights_only=False,map_location="cpu")
                expected=dict(plan=canonical(plan),arm=arm,seed=seed,steps=plan["config"]["steps"],
                    sampler=digest(date_plan(days,arm,seed,plan["config"]["steps"])),
                    weights=hashlib.sha256(np.asarray(weights[arm],dtype="<f8").tobytes()).hexdigest())
                saved=rng_state()
                try:
                    torch.manual_seed(seed)
                    model=DirectTCN(15,16,True)
                    initial=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
                    require(state["binding"]==expected and state["initial"]==initial and
                            0<state["step"]<=plan["config"]["steps"] and len(state["trace"])==state["step"],
                            "D1 checkpoint identity/cursor")
                    model.load_state_dict(state["model"])
                    optimizer=torch.optim.Adam(model.parameters(),lr=plan["config"]["lr"])
                    optimizer.load_state_dict(state["optimizer"])
                    restore_rng(state["rng"])
                finally:
                    restore_rng(saved)
    return "RESUME_PASS"

def scan_d1_processes():
    """Auxiliary diagnostics. An unreadable process is not a confirmed conflict."""
    conflicts=[]
    unverified=[]
    for process in psutil.process_iter(["pid","name"],ad_value=None):
        pid=process.pid
        if pid==os.getpid():
            continue
        field="name"
        try:
            name=process.info.get("name")
            if name is None:
                unverified.append(dict(pid=pid,field=field,reason="name unavailable"))
                continue
            if "python" not in name.lower():
                continue
            field="cmdline"
            cmd=process.cmdline()
            if "run" not in cmd or not any("d1_run.py" in item for item in cmd):
                continue
            field="cwd"
            if Path(process.cwd()).resolve()==ROOT.resolve():
                conflicts.append(pid)
        except (psutil.AccessDenied,psutil.NoSuchProcess,psutil.ZombieProcess) as error:
            unverified.append(dict(pid=pid,field=field,reason=type(error).__name__))
    return dict(conflicts=conflicts,unverified=unverified,
                policy="auxiliary process diagnostics; runtime.lock is authoritative")


def common_preflight(approval=None,resume=False,freeze=False):
    torch.set_num_threads(2)
    days,ids=load(ROOT)
    identity,home,a0home=locate(ROOT,days,ids)
    weights,table,perm,meta,score=frozen_weights(days)
    anchors=replay_anchors(days,home,a0home)
    plan=make_plan(identity)
    if not freeze:
        require(read(ROOT/PENDING)==pending(plan),"frozen plan drift")
    if approval:
        authorize(plan,approval,ROOT/PENDING)
    output=ROOT.parent/FORMAL
    if output.is_dir():
        # Read-only startup must also refuse an output owned by another writer.
        # The final execute() lock remains the authoritative atomic guard.
        with lock(output):
            pass
    state=output_check(plan,days,weights,resume)
    process_scan=scan_d1_processes()
    require(not process_scan["conflicts"],"active D1 process")
    proof=dict(status="PASS",root=str(ROOT),python=sys.executable,allocation="PASS",SC_validity=meta["SC"],
               component_calibration=meta["components"],anchors=anchors,plan_sha256=canonical(plan),
               output=state,approval="PASS" if approval else "PENDING",final_test="SEALED",
               process_scan=process_scan)
    return days,weights,score,meta,home,a0home,plan,proof

def paired(rows):
    f=pd.DataFrame(rows)
    f=f[f.view=="phys"]
    records=[]
    pairs=[(a,b) for a in ARMS for b in ("A0","A3")]
    pairs += [("D1-T","D1-C"),("D1-T","D1-R"),("D1-C","D1-R")]
    for a,b in pairs:
        joined=f[f.method==a].merge(f[f.method==b],on=["domain","seed","group","target"],validate="one_to_one",
                                   suffixes=("_a","_b"))
        for _,row in joined.iterrows():
            base={k:row[k] for k in ("domain","seed","group","target")}
            base["contrast"]=a+"-"+b
            for metric in ("mae","rmse","bias","normalized_mae","energy_mae","peak_mae","ramp_delta_mae"):
                base[metric+"_delta"]=row[metric+"_a"]-row[metric+"_b"]
            records.append(base)
    f=pd.DataFrame(records)
    avg=f.groupby(["domain","group","target","contrast"]).mean(numeric_only=True).reset_index()
    avg["seed"]="mean"
    return pd.concat([f,avg],ignore_index=True)

def report(days,weights,score,meta,home,plan,fits,anchors):
    folder=home/"research_review"
    folder.mkdir(exist_ok=True)
    marker=folder/"COMPLETE.json"
    checkpoint_hashes={f"{a}-S{s}":sha(anchors[a]/(f"S1-REF-S{s}" if a=="A0" else f"A3-S{s}")/"checkpoint.pt")
                       for a in ("A0","A3") for s in SEEDS}
    if marker.exists():
        r=read(marker)
        require(r["plan"]==canonical(plan) and r["fits"]==fits and r["anchors"]==checkpoint_hashes and
                r["files"]=={p.name:sha(p) for p in folder.iterdir() if p!=marker},"D1 evaluation identity")
    else:
        rows=[]
        states=[]
        recomputed=[]
        _,_,original,_=calibrate(days)
        slices=ca.domains(days,score,original["high_severity_threshold"])
        began=time.perf_counter()
        for domain,ids in slices.items():
            preds={}
            if not plan.get("fixture"):
                preds.update(historical_predictions(anchors["A3"],domain,days,ids,{"A0":"A0","A3":"A3"}))
            else:
                for a in ("A0","A3"):
                    for s in SEEDS:
                        ckpt=anchors[a]/(f"S1-REF-S{s}" if a=="A0" else f"A3-S{s}")/"checkpoint.pt"
                        raw=predict(days,ckpt,True,CONFIG,ids)
                        preds[a,s]=(raw,project(raw,days.night[ids]))
            for arm in ARMS:
                for seed in SEEDS:
                    raw=predict(days,home/f"{arm}-S{seed}"/"checkpoint.pt",True,CONFIG,ids)
                    require(np.isfinite(raw).all(),"finite D1 inference")
                    preds[arm,seed]=(raw,project(raw,days.night[ids]))
            csv_file(folder/(domain+"_POINTWISE.csv"),point_rows(days,domain,ids,preds))
            domain_rows=list(metrics(days,domain,ids,preds))
            rows.extend(domain_rows)
            recomputed.extend(recompute(folder/(domain+"_POINTWISE.csv"),domain_rows,days))
            states.extend(state_metrics(days,domain,ids,preds))
        frame=pd.DataFrame(rows)
        frame.to_csv(folder/"METRICS.csv",index=False)
        means=frame.groupby(["domain","method","view","group","target"]).mean(numeric_only=True).reset_index()
        means["seed"]="mean"
        means.to_csv(folder/"TWO_SEED_MEAN_METRICS.csv",index=False)
        paired(rows).to_csv(folder/"PAIRED.csv",index=False)
        csv_file(folder/"WEATHER_STATE_METRICS.csv",states)
        csv_file(folder/"POINTWISE_RECOMPUTATION.csv",recomputed)
        if (ROOT/"D1_FROZEN_WEIGHTS.csv").exists():
            csv_file(folder/"MONTH_WEIGHT_DISTRIBUTION.csv",monthly_weights(pd.read_csv(ROOT/"D1_FROZEN_WEIGHTS.csv")))
        loss,grad,exposure=[],[],[]
        for key,r in fits.items():
            state=torch.load(home/key/"checkpoint.pt",map_location="cpu",weights_only=False)
            for row in state["trace"]:
                loss.append(dict(task=key,**{k:v for k,v in row.items() if k!="gradients"}))
                if row["diagnostic_sampled"]:
                    grad.extend(dict(task=key,step=row["step"],**g) for g in row["gradients"])
            for di in days.history_train:
                exposure.append(dict(task=key,date=str(days.dates[di]),cold=int(di in days.cold),
                                     count=r["date_exposures"][di],weight=weights[r["binding"]["arm"]][di]))
        csv_file(folder/"TRAINING_MECHANISM.csv",loss)
        csv_file(folder/"TARGET_GROUP_GRADIENTS.csv",grad)
        csv_file(folder/"ACTUAL_EXPOSURE.csv",exposure)
        for n in ("D1_FROZEN_WEIGHTS.csv","D1_TCR_COMPONENT_CALIBRATION.json","D1_PREREGISTRATION.md","D1_CAUSAL_CONTRACT.csv"):
            if (ROOT/n).exists():
                import shutil
                shutil.copyfile(ROOT/n,folder/n)
        write_json(folder/"FIT_RECEIPTS.json",fits)
        write_json(folder/"RUN_IDENTITY.json",plan)
        (folder/"START_HERE.md").write_text("Compare each D1 arm to A0 and A3 by seed before seed means. Cold-Val is exploratory development, Train Cold is fitting. SC is one month/label-stratified permutation, not a full causal randomization test. METRICS and PAIRED preserve all objectives and time slices.\nTRAINING_MECHANISM: every update (16000 rows at 2000 steps). TARGET_GROUP_GRADIENTS: steps 1,50,...,2000 (2952 rows). Unmeasured diagnostics are absent, never zero-filled. WEATHER_STATE_METRICS uses Train quartile thresholds.\n",encoding="utf8")
        (folder/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(folder.iterdir()) if p.name!="SHA256SUMS.txt"),encoding="utf8")
        write_json(marker,dict(plan=canonical(plan),fits=fits,anchors=checkpoint_hashes,
                evaluation_seconds=time.perf_counter()-began,files={p.name:sha(p) for p in folder.iterdir() if p!=marker}))
    archive=home/"research_review.zip"
    begin=time.perf_counter()
    if not archive.exists():
        tmp=archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for p in folder.iterdir():
                z.write(p,p.name)
        os.replace(tmp,archive)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and set(z.namelist())=={p.name for p in folder.iterdir()} and
                all(z.read(p.name)==p.read_bytes() for p in folder.iterdir()),"D1 archive identity")
    return sha(archive),read(marker)["evaluation_seconds"],time.perf_counter()-begin

def execute(days,weights,score,meta,home,plan,anchors,resume=False,interrupt=None):
    home.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with lock(home):
        identity=home/"RUN_IDENTITY.json"
        if identity.exists():
            require(resume and read(identity)==plan,"D1 repeated output")
        else:
            require(not resume and all(p.name==".run.lock" for p in home.iterdir()),"occupied D1 output")
            write_json(identity,plan)
        fits={}
        for arm in ARMS:
            for seed in SEEDS:
                key=f"{arm}-S{seed}"
                print(key,flush=True)
                fits[key]=ca.fit(days,weights[arm],home/key,arm,seed,plan["config"],canonical(plan),
                                interrupt[1] if interrupt and interrupt[0]==key else None)
        for seed in SEEDS:
            group=[r for r in fits.values() if r["binding"]["seed"]==seed]
            require(len({r["initial"] for r in group})==1 and len({r["binding"]["sampler"] for r in group})==1,
                    "D1 init and sampling")
        h,evaluation,archiving=report(days,weights,score,meta,home,plan,fits,anchors)
        result=dict(status="COMPLETE",plan_sha256=canonical(plan),fits=fits,archive_sha256=h)
        p=home/"COMPLETE.json"
        if p.exists():
            require(read(p)==result,"completed D1 run")
        else:
            write_json(p,result)
        return result,dict(evaluation_seconds=evaluation,archive_seconds=archiving)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["freeze","preflight","synthetic","run"])
    parser.add_argument("--approval",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.command=="synthetic":
        from d1_acceptance import synthetic
        write_json(ROOT/"SYNTHETIC_END_TO_END_ACCEPTANCE.json",synthetic())
        return
    if args.command=="run":
        require(args.approval is not None,"D1 approval required")
    days,w,score,meta,home,a0home,plan,proof=common_preflight(args.approval,args.resume,args.command=="freeze")
    if args.command=="freeze":
        with (ROOT/PENDING).open("x",encoding="utf8") as f:
            import json
            json.dump(pending(plan),f,indent=2)
        write_json(ROOT/"REAL_PREFLIGHT.json",proof)
        return
    print(__import__("json").dumps(proof,indent=2),flush=True)
    if args.command=="preflight":
        return
    execute(days,w,score,meta,ROOT.parent/FORMAL,plan,{"A0":a0home,"A3":home},args.resume)

if __name__=="__main__":
    main()
