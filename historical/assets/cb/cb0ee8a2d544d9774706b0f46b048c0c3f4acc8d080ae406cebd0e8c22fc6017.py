import hashlib
import numpy as np
import torch
from h96_data import read,sha,require
from h96_fit import DirectTCN,digest
from cold_weights import date_plan
from d1_assets import locate,replay_anchors
from runtime import canonical

def tensor_digest(value):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(str(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        elif isinstance(x,np.ndarray):h.update(str(x.dtype).encode());h.update(x.tobytes())
        else:h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()

def validate(root,days,ids):
    identity,home,a0home=locate(root,days,ids)
    require(read(root/'TRAIN_ONLY_WEIGHT_CALIBRATION.json')['A3_ESS']>.6,'A3 frozen weights')
    anchors={};register=[]
    for seed in (42,3407):
        folder=home/f'A3-S{seed}';receipt=read(folder/'COMPLETE.json')
        state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        model=DirectTCN(15,16,True);model.load_state_dict(state['model'])
        require(state['step']==2000 and len(state['trace'])==2000 and sum(p.numel() for p in model.parameters())==5267,'A3 exact checkpoint')
        require(state['binding']==receipt['binding'] and state['initial']==receipt['initial'],'A3 binding/init')
        require(len(state['optimizer']['state'])==len(list(model.parameters())) and len(state['rng'])==3,'Adam/RNG persisted')
        require(all(float(v['step'])==2000 and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all()
                    for v in state['optimizer']['state'].values()),'A3 per-parameter Adam moments and update counters')
        schedule=date_plan(days,'A3',seed,4000)
        require(digest(schedule[:2000])==receipt['binding']['sampler'] and not np.array_equal(schedule[:2000],schedule[2000:]),'A3 continuation sampling')
        anchors[str(seed)]=dict(path=str(folder/'checkpoint.pt'),sha256=sha(folder/'checkpoint.pt'),
             model_tensor_sha256=tensor_digest(state['model']),optimizer_sha256=tensor_digest(state['optimizer']),
             rng_sha256=tensor_digest(state['rng']),appended_sampler_sha256=digest(schedule[2000:]),
             original_sampler_sha256=digest(schedule[:2000]),weights_sha256=state['binding']['weights'])
        register.append(dict(seed=seed,**anchors[str(seed)]))
    d1=root.parent/'CHIFENG_H96_CA_D1_FORMAL'
    rec=read(d1/'COMPLETE.json');plan=read(d1/'RUN_IDENTITY.json')
    require(rec['status']=='COMPLETE' and canonical(plan)==rec['plan_sha256']=='63b0a130ab780db69a29c2c98356ce77c59cfac95e0fdd0748722fd6edb51ee3','formal D1 identity')
    require(len(rec['fits'])==8 and sha(d1/'research_review.zip')==rec['archive_sha256'],'D1 completed archive')
    for name,r in rec['fits'].items():
        require(r==read(d1/name/'COMPLETE.json') and sha(d1/name/'checkpoint.pt')==r['checkpoint_sha256'] and r['step']==2000,'D1 fit '+name)
    review=read(d1/'research_review/COMPLETE.json')
    require(all(sha(d1/'research_review'/n)==h for n,h in review['files'].items()),'D1 evaluation identities')
    identity.update(P_A3_initialization=anchors,D1_completed=rec,D1_review=review)
    replay=replay_anchors(days,home,a0home)
    return identity,home,register,replay
