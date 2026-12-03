import argparse,os,sys
from pathlib import Path
import numpy as np
import torch
from h96_data import load,read,sha,require
from p_process_features import build_features
from cold_weights import calibrate,date_plan
from frozen_allocation import compare_csv,compare_json
from runtime import canonical,write_json,lock
from popt_assets import validate

ROOT=Path(__file__).resolve().parents[1]
FORMAL='CHIFENG_H96_POPT_FORMAL'
ARMS=tuple('O'+str(i) for i in range(7));SEEDS=(42,3407)
CONFIG=dict(steps=2000,batch=40,threads=2,checkpoint_every=50,gradient_diagnostic_every=50,
    base_lr=.0001,process_lr=.001,lambda_anchor=.1,device='cpu',milestones=[0,250,500,1000,1500,2000])
STATUS='RESEARCHER_APPROVED_H96_POPT'

def processes():
    import psutil
    conflicts=[];unknown=[]
    for p in psutil.process_iter(['pid','name'],ad_value=None):
        if p.pid==os.getpid():continue
        field='name'
        try:
            name=p.info.get('name')
            if name is None:unknown.append(dict(pid=p.pid,field=field,reason='unavailable'));continue
            if 'python' not in name.lower():continue
            field='cmdline';cmd=p.cmdline()
            if 'run' not in cmd or not any('popt_run.py' in item for item in cmd):continue
            field='cwd'
            if Path(p.cwd()).resolve()==ROOT.resolve():conflicts.append(p.pid)
        except (psutil.AccessDenied,psutil.NoSuchProcess,psutil.ZombieProcess) as error:
            unknown.append(dict(pid=p.pid,field=field,reason=type(error).__name__))
    return dict(conflicts=conflicts,unverified=unknown)

def plan_for(assets,caches):
    files=[*sorted((ROOT/'src').glob('*.py')),*[ROOT/n for n in ('POPT_RESEARCH_PROTOCOL.md','POPT_EXPERIMENT_MATRIX.csv',
        'POPT_OPTIMIZATION_AND_ANCHOR_SPEC.md','P_TRAIN_ONLY_TRANSFORMS.json','C_R_TRAIN_SEVERITY.csv','TRAIN_ONLY_WEIGHT_CALIBRATION.json')]]
    return dict(config=CONFIG,tasks=[f'{a}-S{s}' for a in ARMS for s in SEEDS],assets=assets,
        teacher_caches={str(s):dict(sha256=caches[s]['sha256'],metadata=caches[s]['metadata']) for s in SEEDS},
        output=FORMAL,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},final_test='SEALED',
        runtime=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__))
def pending(plan):return dict(status='PENDING',researcher='',plan=plan,plan_sha256=canonical(plan),approved_plan_sha256='')
def authorize(plan,path):
    p=read(ROOT/'POPT_APPROVAL_PENDING.json');a=read(path);who=a.get('researcher')
    require(p==pending(plan),'frozen POPT plan')
    require(isinstance(who,str) and who.strip() and a==dict(p,status=STATUS,researcher=who,approved_plan_sha256=canonical(plan)),'POPT independent approval')

def stage_teacher_caches(output,caches,create=False):
    import shutil
    for seed,cache in caches.items():
        source=Path(cache['path']);target=output/'teacher_cache'/source.name
        meta=target.with_suffix('.json')
        if target.exists():require(sha(target)==cache['sha256'],'output teacher cache identity')
        elif create:
            require(sha(source)==cache['sha256'],'source teacher cache identity')
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        if meta.exists():require(read(meta)==cache['metadata'],'output teacher metadata identity')
        elif create:write_json(meta,cache['metadata'])

def preflight(approval=None,resume=False,freeze=False):
    torch.set_num_threads(2)
    days,ids=load(ROOT);features,transforms=build_features(days)
    require(canonical(transforms)==canonical(read(ROOT/'P_TRAIN_ONLY_TRANSFORMS.json')),'original Train-only transforms')
    assets,a3home,phome,register,replay,p_replay=validate(ROOT,days,ids,features)
    weights,table,meta,score=calibrate(days)
    compare_csv(ROOT/'C_R_TRAIN_SEVERITY.csv',table);compare_json(meta,read(ROOT/'TRAIN_ONLY_WEIGHT_CALIBRATION.json'))
    require(all(a['weights_sha256']==__import__('hashlib').sha256(np.asarray(weights['A3'],dtype='<f8').tobytes()).hexdigest()
                for a in assets['P_A3_initialization'].values()),'exact A3 supervision bytes')
    from popt_teacher import ensure_cache
    caches={s:ensure_cache(days,s,a3home/f'A3-S{s}/checkpoint.pt',ROOT/'teacher_cache',create=False) for s in SEEDS}
    plan=plan_for(assets,caches)
    if not freeze:require(read(ROOT/'POPT_APPROVAL_PENDING.json')==pending(plan),'POPT source or asset drift')
    if approval:authorize(plan,approval)
    scan=processes();require(not scan['conflicts'],'active POPT task')
    output=ROOT.parent/FORMAL
    if output.exists():
        with lock(output):pass
        require(resume and read(output/'RUN_IDENTITY.json')==plan,'existing output or wrong resume identity')
        stage_teacher_caches(output,caches)
        from popt_train import validate_resume
        for arm in ARMS:
            for seed in SEEDS:
                place=output/f'{arm}-S{seed}'
                if (place/'checkpoint.pt').exists() or (place/'COMPLETE.json').exists():
                    validate_resume(days,features,weights['A3'],place,arm,seed,CONFIG,canonical(plan),a3home/f'A3-S{seed}/checkpoint.pt',caches[seed])
    else:require(not resume,'no output to resume')
    proof=dict(status='PASS',root=str(ROOT),python=sys.executable,plan_sha256=canonical(plan),
        a3_register=register,A3_replay=replay,P_reference_replay=p_replay,teacher_cache_sha256={str(s):caches[s]['sha256'] for s in SEEDS},
        process_scan=scan,legal_train_days=len(days.history_train),output='ABSENT' if not output.exists() else 'VALIDATED',
        approval='PASS' if approval else 'PENDING',action='READ_ONLY_PREFLIGHT',final_test='SEALED')
    return days,features,weights['A3'],a3home,plan,caches,proof

def execute(days,features,weights,a3home,plan,caches,output,resume=False,interrupt=None):
    from popt_train import fit
    from popt_evaluate import evaluate_and_archive
    output=Path(output);output.mkdir(parents=True,exist_ok=True);torch.use_deterministic_algorithms(True)
    with lock(output):
        identity=output/'RUN_IDENTITY.json'
        if identity.exists():require(resume and read(identity)==plan,'existing run identity')
        else:
            require(not resume and all(p.name=='.run.lock' for p in output.iterdir()),'occupied POPT output')
            write_json(identity,plan)
        stage_teacher_caches(output,caches,create=True)
        fits={}
        for arm in ARMS:
            for seed in SEEDS:
                task=f'{arm}-S{seed}';print(task,flush=True)
                fits[task]=fit(days,features,weights,output/task,arm,seed,plan['config'],canonical(plan),
                    a3home/f'A3-S{seed}/checkpoint.pt',caches[seed],interrupt[1] if interrupt and interrupt[0]==task else None)
        review=evaluate_and_archive(days,features,output,plan,fits,a3home)
        result=dict(status='COMPLETE',plan_sha256=canonical(plan),fits=fits,review=review)
        marker=output/'COMPLETE.json'
        if marker.exists():require(read(marker)['fits']==fits and read(marker)['plan_sha256']==canonical(plan),'completion identity')
        else:write_json(marker,result)
        return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze','preflight','run','status'])
    parser.add_argument('--approval',type=Path);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.command=='status':
        home=ROOT.parent/FORMAL
        tasks={f'{a}-S{s}':read(home/f'{a}-S{s}/COMPLETE.json') if (home/f'{a}-S{s}/COMPLETE.json').exists() else
               dict(status='INCOMPLETE' if (home/f'{a}-S{s}').exists() else 'NOT_STARTED') for a in ARMS for s in SEEDS}
        print(__import__('json').dumps(dict(output=str(home),exists=home.exists(),processes=processes(),tasks=tasks),indent=2));return
    if args.command=='run':require(args.approval is not None,'POPT approval required')
    days,features,weights,a3home,plan,caches,proof=preflight(args.approval,args.resume,args.command=='freeze')
    if args.command=='freeze':
        require(not (ROOT/'POPT_APPROVAL_PENDING.json').exists(),'do not overwrite pending plan')
        write_json(ROOT/'POPT_APPROVAL_PENDING.json',pending(plan));write_json(ROOT/'POPT_REAL_PREFLIGHT.json',proof)
    print(__import__('json').dumps(proof,indent=2))
    if args.command=='run':execute(days,features,weights,a3home,plan,caches,ROOT.parent/FORMAL,args.resume)
if __name__=='__main__':main()
