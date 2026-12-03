import argparse,os,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
from h96_data import load,read,sha,require
from cold_weights import calibrate,date_plan
from frozen_allocation import compare_csv,compare_json
from h96_fit import digest
from runtime import canonical,write_json,lock
from p_assets import validate

ROOT=Path(__file__).resolve().parents[1]
FORMAL='CHIFENG_H96_P_PROCESS_MODEL_FORMAL'
ARMS=tuple('P'+str(i) for i in range(7))
SEEDS=(42,3407)
CONFIG=dict(steps=2000,batch=40,width=16,lr=.001,threads=2,checkpoint_every=50,gradient_diagnostic_every=50,
            initialization='formal A3 model, inherited Adam and RNG; appended natural sequence 2001:4000',device='cpu')
STATUS='RESEARCHER_APPROVED_H96_P_PROCESS'

def processes():
    found=[];unknown=[]
    for p in psutil.process_iter(['pid','name'],ad_value=None):
        if p.pid==os.getpid():continue
        field='name'
        try:
            name=p.info.get('name')
            if name is None:
                unknown.append(dict(pid=p.pid,field=field,reason='unavailable'));continue
            if 'python' not in name.lower():continue
            field='cmdline';cmd=p.cmdline()
            if 'run' not in cmd or not any('p_run.py' in s for s in cmd):continue
            field='cwd'
            if Path(p.cwd()).resolve()==ROOT.resolve():found.append(p.pid)
        except (psutil.AccessDenied,psutil.NoSuchProcess,psutil.ZombieProcess) as error:
            unknown.append(dict(pid=p.pid,field=field,reason=type(error).__name__))
    return dict(conflicts=found,unverified=unknown)

def plan_for(assets):
    files=[*sorted((ROOT/'src').glob('*.py')),ROOT/'P_RESEARCH_PROTOCOL.md',ROOT/'P0_P6_EXPERIMENT_MATRIX.csv',
           ROOT/'P_CAUSAL_CONTRACT.md',ROOT/'A3_PROCESS_MECHANISM_SPEC.md',ROOT/'P_RESEARCH_DECISION_REGISTER.md',
           ROOT/'P_TRAIN_ONLY_TRANSFORMS.json',ROOT/'C_R_TRAIN_SEVERITY.csv',ROOT/'TRAIN_ONLY_WEIGHT_CALIBRATION.json']
    return dict(config=CONFIG,tasks=[f'{a}-S{s}' for a in ARMS for s in SEEDS],assets=assets,output=FORMAL,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},final_test='SEALED',
                runtime=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__))

def pending(plan):return dict(status='PENDING',researcher='',plan=plan,plan_sha256=canonical(plan),approved_plan_sha256='')

def authorize(plan,path):
    template=read(ROOT/'P_APPROVAL_PENDING.json');actual=read(path);who=actual.get('researcher')
    require(template==pending(plan),'frozen P plan')
    require(isinstance(who,str) and who.strip() and actual==dict(template,status=STATUS,researcher=who,
            approved_plan_sha256=canonical(plan)),'P independent approval')

def preflight(approval=None,resume=False,freeze=False):
    torch.set_num_threads(2)
    days,ids=load(ROOT)
    assets,a3home,register,replay=validate(ROOT,days,ids)
    from p_process_features import build_features
    features,transforms=build_features(days)
    compare_json(transforms,read(ROOT/'P_TRAIN_ONLY_TRANSFORMS.json'))
    require(canonical(transforms)==canonical(read(ROOT/'P_TRAIN_ONLY_TRANSFORMS.json')),'exact Train-only transforms')
    weights,table,calibration,score=calibrate(days)
    compare_csv(ROOT/'C_R_TRAIN_SEVERITY.csv',table)
    compare_json(calibration,read(ROOT/'TRAIN_ONLY_WEIGHT_CALIBRATION.json'))
    weight_hash=__import__('hashlib').sha256(np.asarray(weights['A3'],dtype='<f8').tobytes()).hexdigest()
    require(all(v['weights_sha256']==weight_hash for v in assets['P_A3_initialization'].values()),'exact original A3 supervision bytes')
    plan=plan_for(assets)
    if not freeze:require(read(ROOT/'P_APPROVAL_PENDING.json')==pending(plan),'P plan drift')
    if approval:authorize(plan,approval)
    scan=processes();require(not scan['conflicts'],'active P process')
    output=ROOT.parent/FORMAL
    if output.exists():
        with lock(output):pass
        require(resume and read(output/'RUN_IDENTITY.json')==plan,'existing output or incompatible resume')
        from p_train import fit
        for arm in ARMS:
            for seed in SEEDS:
                place=output/f'{arm}-S{seed}'
                if (place/'COMPLETE.json').exists():
                    fit(days,features,weights['A3'],place,arm,seed,CONFIG,canonical(plan),a3home/f'A3-S{seed}/checkpoint.pt')
                elif (place/'checkpoint.pt').exists():
                    # Validate all state identity through the trainer's read-only resume helper.
                    from p_train import validate_resume
                    validate_resume(days,features,weights['A3'],place,arm,seed,CONFIG,canonical(plan),a3home/f'A3-S{seed}/checkpoint.pt')
    else:require(not resume,'no P run to resume')
    proof=dict(status='PASS',root=str(ROOT),python=sys.executable,plan_sha256=canonical(plan),
        A3_initialization=register,original_prediction_replay=replay,process_scan=scan,
        legal_train_days=len(days.history_train),output='EXISTS_VALIDATED' if output.exists() else 'ABSENT',
        approval='PASS' if approval else 'PENDING',formal_fits_started=output.exists(),
        action='READ_ONLY_PREFLIGHT',final_test='SEALED')
    return days,features,weights['A3'],score,a3home,plan,proof

def execute(days,features,weights,score,a3home,plan,output,resume=False,interrupt=None):
    from p_train import fit
    from p_evaluate import evaluate_and_archive
    output.mkdir(exist_ok=True,parents=True)
    torch.use_deterministic_algorithms(True)
    with lock(output):
        marker=output/'RUN_IDENTITY.json'
        if marker.exists():require(resume and read(marker)==plan,'run already exists or identity changed')
        else:
            require(not resume and all(p.name=='.run.lock' for p in output.iterdir()),'occupied P output')
            write_json(marker,plan)
        receipts={}
        for arm in ARMS:
            for seed in SEEDS:
                task=f'{arm}-S{seed}';print(task,flush=True)
                receipts[task]=fit(days,features,weights,output/task,arm,seed,plan['config'],canonical(plan),
                    a3home/f'A3-S{seed}/checkpoint.pt',interrupt[1] if interrupt and interrupt[0]==task else None)
        review=evaluate_and_archive(days,features,output,plan,receipts,a3home)
        result=dict(status='COMPLETE',plan_sha256=canonical(plan),fits=receipts,review=review)
        if (output/'COMPLETE.json').exists():
            old=read(output/'COMPLETE.json')
            require(old['plan_sha256']==result['plan_sha256'] and old['fits']==receipts,'completion changed')
        else:write_json(output/'COMPLETE.json',result)
        return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze','preflight','run','status'])
    parser.add_argument('--approval',type=Path);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.command=='status':
        output=ROOT.parent/FORMAL
        print(__import__('json').dumps(dict(output=str(output),exists=output.exists(),processes=processes(),
              complete=read(output/'COMPLETE.json') if (output/'COMPLETE.json').exists() else None),indent=2));return
    if args.command=='run':require(args.approval is not None,'P approval required')
    values=preflight(args.approval,args.resume,args.command=='freeze')
    days,features,weights,score,a3home,plan,proof=values
    if args.command=='freeze':
        require(not (ROOT/'P_APPROVAL_PENDING.json').exists(),'do not overwrite frozen approval')
        write_json(ROOT/'P_APPROVAL_PENDING.json',pending(plan));write_json(ROOT/'P_REAL_PREFLIGHT.json',proof)
    print(__import__('json').dumps(proof,indent=2))
    if args.command=='run':execute(days,features,weights,score,a3home,plan,ROOT.parent/FORMAL,args.resume)

if __name__=='__main__':main()
