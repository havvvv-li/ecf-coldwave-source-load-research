import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

from h96_data import read, require, sha
from h96_fit import digest
from runtime import canonical, lock, write_json
from h_assets import actual
from h_evaluate import archive_review
from h_model import ARMS, SEEDS, fairness
from h_train import fit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent/'CHIFENG_H96_H_DUALPATH_FORMAL_R1'
STATUS = 'RESEARCHER_APPROVED_H96_H_DUALPATH_R1'
TASKS = [f'{a}-S{s}' for a in ARMS for s in SEEDS]
CONFIG = dict(steps=2000,batch=40,device='cpu',threads=2,lr=.001,checkpoint_every=50,
              milestones=[0,250,500,1000,1500,2000],primary_step=2000,
              sampler='A3[4000:6000]',weighted_loss='A3 weighted normalized L1',lambda_sep=.01,lambda_anchor=.10)


def setup():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def processes():
    observed = dict(conflicts=[],unverified=[])
    for proc in psutil.process_iter(['name'],ad_value=None):
        if proc.pid==os.getpid():
            continue
        field = 'name'
        try:
            name = proc.info.get('name')
            if name is None:
                observed['unverified'].append(dict(pid=proc.pid,field=field,reason='unavailable'))
                continue
            if 'python' not in name.lower():
                continue
            field = 'cmdline'
            args = proc.cmdline()
            scripts = [Path(x) for x in args if Path(x).name.lower()=='h_run.py']
            if 'run' not in args or not scripts:
                continue
            script = scripts[0]
            if not script.is_absolute():
                field = 'cwd'
                script = Path(proc.cwd())/script
            if script.resolve()==Path(__file__).resolve():
                observed['conflicts'].append(proc.pid)
        except (psutil.AccessDenied,psutil.ZombieProcess,psutil.NoSuchProcess) as e:
            observed['unverified'].append(dict(pid=proc.pid,field=field,reason=type(e).__name__))
    return observed


def pending(plan):
    return dict(status='PENDING',researcher='',approved_plan_sha256='',plan=plan,plan_sha256=canonical(plan))


def authorize(plan,path):
    a = read(path)
    name = a.get('researcher')
    require(isinstance(name,str) and name.strip() and a==dict(pending(plan),status=STATUS,
            researcher=name,approved_plan_sha256=canonical(plan)), 'H approval/hash mismatch')


def build_plan(assets,samplers):
    files = sorted((ROOT/'src').glob('*.py'))
    files += [ROOT/n for n in ('H_RESEARCH_PROTOCOL.md','H_MODEL_SPEC.md','H_EXPERIMENT_MATRIX.csv',
                               'H_FAIRNESS_AND_PARAMETER_AUDIT.csv','H_LOSS_SPEC.md','H_EVALUATION_SPEC.md','P_TRAIN_ONLY_TRANSFORMS.json','C_R_TRAIN_SEVERITY.csv',
                               'TRAIN_ONLY_WEIGHT_CALIBRATION.json')]
    schedule = {}
    for seed, matrix in samplers.items():
        path = ROOT/'audit'/f'SAMPLER_S{seed}.npy'
        require(np.array_equal(np.load(path,allow_pickle=False),matrix),'frozen sampler content')
        schedule[str(seed)] = dict(file=path.relative_to(ROOT).as_posix(),sha256=sha(path),
                                   digest=digest(matrix),steps=2000,exposures=80000)
    plan = dict(tasks=TASKS,config=CONFIG,assets=assets,samplers=schedule,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},output=OUTPUT.name,
                architecture=fairness(),final_test='SEALED',
                runtime=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__))
    return json.loads(json.dumps(plan,allow_nan=False))


def output_check(output,plan,resume):
    if not output.exists():
        require(not resume,'no formal output to resume')
        return
    require(resume and (output/'RUN_IDENTITY.json').exists() and read(output/'RUN_IDENTITY.json')==plan,
            'existing output requires matching resume identity')
    if (output/'.run.lock').exists():
        with lock(output):
            pass


def preflight(approval=None,resume=False,freeze=False):
    setup()
    scan = processes()
    require(not scan['conflicts'],'confirmed active H run')
    if not resume:
        require(not OUTPUT.exists(),'formal output already exists')
    data,assets,parity,replay=actual(ROOT,create=freeze)
    samplers=data[5]
    plan = build_plan(assets,samplers)
    if not freeze:
        require(read(ROOT/'H_APPROVAL_PENDING.json')==pending(plan),'frozen H plan drift')
    if approval is not None:
        authorize(plan,approval)
    output_check(OUTPUT,plan,resume)
    proof = dict(status='PASS',windows=os.name=='nt',python=sys.executable,plan_sha256=canonical(plan),
                 assets=assets,replay=replay,step0=parity,process_scan=scan,output='EXISTS' if OUTPUT.exists() else 'ABSENT',
                 approval='PASS' if approval else 'PENDING',formal_updates=0,final_test='SEALED')
    return data,plan,proof


def execute(data,plan,output,resume=False,interrupt=None,approval=None):
    setup()
    days,features,weights,domains,anchors,samplers,formal = data
    fixture = plan['config'].get('fixture',False)
    require((fixture and formal is None and output != OUTPUT) or
            (not fixture and output==OUTPUT and formal is not None),'fixture and real output isolation')
    if not fixture:
        require(interrupt is None and approval is not None,'independent formal approval required')
        authorize(plan,approval)
    output.mkdir(parents=True,exist_ok=True)
    with lock(output):
        owner = output/'RUN_IDENTITY.json'
        if owner.exists():
            require(resume and read(owner)==plan,'existing run identity')
        else:
            require(not resume and all(p.name=='.run.lock' for p in output.iterdir()),'occupied H output')
            write_json(owner,plan)
        fits = {}
        for arm in ARMS:
            for seed in SEEDS:
                task = f'{arm}-S{seed}'
                print(task,flush=True)
                fits[task] = fit(days,features,weights,anchors[seed],samplers[seed],output/task,
                                 arm,seed,plan['config'],canonical(plan),
                                 interrupt[1] if interrupt and interrupt[0]==task else None)
        marker = output/'COMPLETE.json'
        review = archive_review(days,features,domains,anchors,output,plan,fits,formal)
        result = dict(status='COMPLETE',plan_sha256=canonical(plan),fits=fits,review=review)
        if marker.exists():
            prior = read(marker)
            require(prior['fits']==fits and prior['plan_sha256']==canonical(plan)
                    and prior['review']['sha256']==review['sha256'],'run completion identity')
            return prior
        write_json(marker,result)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('preflight','freeze','run','status'))
    parser.add_argument('--approval',type=Path)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if args.command=='status':
        status = {task:'COMPLETE_RECEIPT_PRESENT' if (OUTPUT/task/'COMPLETE.json').exists()
                  else 'CHECKPOINT_PRESENT' if (OUTPUT/task/'checkpoint.pt').exists() else 'NOT STARTED'
                  for task in TASKS}
        print(json.dumps(dict(output=str(OUTPUT),exists=OUTPUT.exists(),tasks=status,processes=processes()),indent=2))
        return
    if args.command=='run':
        require(args.approval is not None,'H formal approval required')
    if args.command=='freeze':
        require(not (ROOT/'H_APPROVAL_PENDING.json').exists(),'cannot overwrite frozen plan')
        require(args.approval is None and not args.resume,'freeze is preparation only')
    data,plan,proof = preflight(args.approval,args.resume,args.command=='freeze')
    if args.command=='freeze':
        write_json(ROOT/'H_APPROVAL_PENDING.json',pending(plan))
        write_json(ROOT/'H_ASSET_REGISTER.json',dict(status='PASS',assets=proof['assets'],replay=proof['replay'],step0=proof['step0']))
    print(json.dumps(proof,indent=2,ensure_ascii=True))
    if args.command=='run':
        execute(data,plan,OUTPUT,args.resume,approval=args.approval)


if __name__=='__main__':
    main()

