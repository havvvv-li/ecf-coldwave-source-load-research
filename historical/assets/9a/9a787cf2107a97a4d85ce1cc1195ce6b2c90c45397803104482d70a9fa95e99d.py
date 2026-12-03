"""Sparse diagnostics (steps 1,3,50 multiples,last); every-step losses in trace.
Frozen-base task probe uses a temporary clone with gradients enabled. No optimizer
or training RNG is advanced; original requires_grad, gradients and diagnostics persist.
"""
import copy
from pathlib import Path
import torch
from h96_fit import rng_state, restore_rng
from h96_data import require
from p_train import state_hash

def diagnostics(model, before, after=False):
    result = {}
    for name,p in model.named_parameters():
        key = name.split('.')[0]
        row = result.setdefault(key,dict(parameters=0,param_norm=0.,grad_norm=0.,update_norm=0.))
        row['parameters'] += p.numel()
        row['param_norm'] += float(before[name].square().sum())
        row['grad_norm'] += float(p.grad.square().sum()) if p.grad is not None else 0.
        row['update_norm'] += float((p.detach()-before[name]).square().sum()) if after else 0.
    for row in result.values():
        for k in ('param_norm','grad_norm','update_norm'): row[k] **= .5
        row['relative_update'] = row['update_norm']/max(row['param_norm'],1e-30)
    return result

def task_probe(model,x,h,process,y):
    previous = rng_state()
    try:
        clone = copy.deepcopy(model)
        clone.base.requires_grad_(True)
        clone.eval()
        shared = list(clone.base.weather.parameters()) + list(clone.base.history.parameters()) + list(clone.base.blocks.parameters())
        pred = clone(x,h,process)
        gradients=[]
        for task in range(3):
            g = torch.autograd.grad((pred[...,task]-y[...,task]).abs().mean(),shared,retain_graph=task<2,allow_unused=True)
            gradients.append(torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for p,v in zip(shared,g)]))
        norms=[float(g.norm()) for g in gradients]
        return dict(method='temporary_clone_shared_base_heads_excluded', norms=norms,
            relative_norms=[n/max(sum(norms),1e-30) for n in norms],
            cosine={f'{a}-{b}':float(torch.dot(gradients[a],gradients[b])/max(norms[a]*norms[b],1e-30)) for a,b in ((0,1),(0,2),(1,2))})
    finally:
        restore_rng(previous)

def snapshot(home,model,step,binding,initial):
    folder=Path(home)/'eval_snapshots'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'step{step:04d}.pt'
    value=dict(step=step,cumulative_step=2000+step,binding=binding,initial=initial,model=model.state_dict())
    if path.exists():
        require(state_hash(torch.load(path,map_location='cpu',weights_only=False)) == state_hash(value), 'immutable snapshot changed')
    else:
        with path.open('xb') as f: torch.save(value,f)
