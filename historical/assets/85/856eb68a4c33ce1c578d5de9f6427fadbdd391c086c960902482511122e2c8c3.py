from pathlib import Path
import zipfile
import numpy as np
import torch

from h96_data import read,require,sha
from popt_train import state_hash
from runtime import canonical
from s_o4_assets import real_assets,inputs
from h_model import ARMS,SEEDS,DualPath,fairness
from h_teacher import cache

DESIGN='CHIFENG_H96_H_FEATURE_AUDIT_AND_DESIGN_FREEZE_20261119'
DESIGN_SHA='357aad44afa4b9a34699c0f04050e917b1ccd4b925f696cc5350d8cafb2c9afe'
S_PLAN='7a2145acaae82f999936cf3bd847431bfea3cc3c5bdcc84caa97e41d79223a68'

def actual(root,create=False):
    s=root.parent/'CHIFENG_H96_S_O4_SHARED_PRIVATE_PRODUCTION_READY_R1'
    sf=root.parent/'CHIFENG_H96_S_O4_SHARED_PRIVATE_FORMAL_R1'
    sz=s.with_suffix('.zip')
    design=root/'audit'/(DESIGN+'.zip')
    require(sha(design)==DESIGN_SHA,'design archive identity')
    with zipfile.ZipFile(design) as z:
        require(z.testzip() is None,'design CRC')
        for name in ('H1_H4_FEATURE_CONTRACT.json','H1_H4_LOSS_AND_CONSTRAINT_SPEC.md'):
            require(bool(z.read(DESIGN+'/'+name)),'design member '+name)
    splan=read(sf/'RUN_IDENTITY.json')
    approval=read(s/'S_APPROVED.json')
    done=read(sf/'COMPLETE.json')
    require(canonical(splan)==done['plan_sha256']==approval['plan_sha256']==approval['approved_plan_sha256']==S_PLAN
            and splan==approval['plan'] and approval['status']=='RESEARCHER_APPROVED_H96_S_O4_R1'
            and bool(approval['researcher']) and splan['final_test']=='SEALED'
            and done['status']=='COMPLETE' and len(done['fits'])==8,'S run authority')
    for name,h in splan['sources'].items():
        require(sha(s/name)==h,'S frozen source '+name)
    for task,row in done['fits'].items():
        place=sf/task
        require(row==read(place/'COMPLETE.json') and sha(place/'checkpoint.pt')==row['checkpoint_sha256']
                and row['step']==2000 and len(row['snapshots'])==6,'S receipt '+task)
        for step,value in row['snapshots'].items():
            require(sha(place/'eval_snapshots'/f'step{int(step):04d}.pt')==value,'S snapshot')
    require(sha(sf/'research_review.zip')==done['review']['sha256'],'S review identity')
    with torch.no_grad():
        days,features,weights,domains,anchors,samplers,old,replay,pformal=real_assets(root)
    require(canonical(old)==canonical(splan['assets']),'identical authoritative O4 inputs')
    teachers={}
    parity=[]
    for seed in SEEDS:
        schedule=splan['samplers'][str(seed)]
        file=s/schedule['file']
        require(sha(file)==schedule['sha256'] and np.array_equal(np.load(file,allow_pickle=False),samplers[seed]),'S exact legal sampler')
        a=anchors[seed]
        data_id=canonical(dict(data=old['data'],transforms=old['transforms_sha256'],
                               model=sha(root/'src/p_models.py'),features=sha(root/'src/p_process_features.py'),
                               loader=sha(root/'src/h96_data.py'),inputs=sha(root/'src/s_o4_assets.py')))
        a['teacher'],teachers[str(seed)]=cache(root/'audit',days,features,seed,a,data_id,
                                  old['anchors'][str(seed)]['sha256'],create=create)
        models=[DualPath(arm,a['state'],seed).eval() for arm in ARMS]
        for m,spec in zip(models,fairness()):
            require(sum(p.numel() for p in m.o4.parameters())==6427
                    and sum(p.numel() for p in m.parameters() if p.requires_grad)==spec['added_parameters']
                    and all(not p.requires_grad for p in m.o4.parameters())
                    and state_hash(m.o4.state_dict())==old['anchors'][str(seed)]['model_hash'],'H model budget/frozen state')
        with torch.no_grad():
            for domain,ids in domains.items():
                for j in range(0,len(ids),16):
                    chosen=ids[j:j+16]
                    x=inputs(days,features,chosen)
                    baseline=models[0].o4(*x)
                    for m in models:
                        require(torch.equal(m(*x),baseline) and torch.equal(m(*x,off=True),baseline),'H bitwise step0 '+domain)
                parity.append(dict(seed=seed,domain=domain,days=len(ids),arms=len(models),max_abs=0.))
            ids=samplers[seed][0]
            exact=models[0].o4(*inputs(days,features,ids))
            require(torch.allclose(exact,torch.as_tensor(a['teacher'][ids]),rtol=0,atol=1e-6),'Batch40 teacher parity')
    lineage=dict(O4=old,design_sha256=DESIGN_SHA,S_plan_sha256=S_PLAN,S_zip_sha256=sha(sz),
                 S_approval_sha256=sha(s/'S_APPROVED.json'),S_formal_complete_sha256=sha(sf/'COMPLETE.json'),
                 S_review_sha256=done['review']['sha256'],teachers=teachers,
                 S_pointwise={name:h for name,h in read(sf/'research_review/COMPLETE.json')['files'].items() if name.endswith('_POINTWISE.csv')})
    return (days,features,weights,domains,anchors,samplers,sf),lineage,parity,replay

