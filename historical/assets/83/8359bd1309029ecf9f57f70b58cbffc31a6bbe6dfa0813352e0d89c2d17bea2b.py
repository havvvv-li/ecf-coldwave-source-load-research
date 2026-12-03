import random
import time

import numpy as np
import torch

from h96_data import read, require, sha
from h96_fit import atomic_checkpoint, digest, rng_state, restore_rng
from popt_train import state_hash
from runtime import write_json
from s_o4_assets import inputs
from h_model import DualPath
from h_loss import separation,LAMBDA_SEP,LAMBDA_ANCHOR
from h_teacher import content


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def save_snapshot(home, model, step, binding):
    folder = home/'eval_snapshots'
    folder.mkdir(exist_ok=True)
    path = folder/f'step{step:04d}.pt'
    snapshot = dict(model=model.state_dict(), step=step, binding=binding,
                    frozen=state_hash(model.o4.state_dict()))
    if path.exists():
        require(state_hash(load_checkpoint(path)) == state_hash(snapshot), 'immutable snapshot '+str(path))
    else:
        atomic_checkpoint(path, snapshot)
    return sha(path)


def gradients(losses,model,params):
    named=[name for name,p in model.named_parameters() if p.requires_grad]
    shared=[]
    private=[]
    for k in range(3):
        gs=torch.autograd.grad(losses[k],params,retain_graph=True,allow_unused=True)
        for name,g in zip(named,gs):
            if g is None:
                continue
            if name.startswith(('private.','routers.')) and int(name.split('.')[1])%3!=k:
                require(not torch.count_nonzero(g).item(),'cross-target supervision')
            if name=='context':
                require(not torch.count_nonzero(g[[j for j in range(6) if j%3!=k]]).item(),'cross-target routing context')
        shared.append(torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
            for name,p,g in zip(named,params,gs) if name.startswith('shared.')]))
        vector=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
            for name,p,g in zip(named,params,gs) if name.startswith(f'private.{k}.')])
        private.append(float(vector.norm()))
    norms=[float(v.norm()) for v in shared]
    angles={f'{i}-{j}':float(torch.nn.functional.cosine_similarity(shared[i],shared[j],dim=0))
            if norms[i]*norms[j] else None for i,j in ((0,1),(0,2),(1,2))}
    return dict(shared_norms=norms,cosines=angles,private_norms=private,isolated=True)


def grad_norm(gradient):
    return sum(float(g.square().sum()) for g in gradient if g is not None)**.5


def fit(days, features, weights, anchor, schedule, home, arm, seed, config, plan_hash, interrupt=None):
    steps = config['steps']
    require((steps == 2000 and not config.get('fixture')) or
            (config.get('fixture') and steps == 52), 'production versus synthetic budget')
    dates = schedule[:steps]
    require(dates.shape == (steps,40) and np.isin(dates,days.history_train).all(), 'legal sampler')
    frozen = state_hash(anchor['state'])
    teacher = anchor.get('teacher')
    require(teacher is not None and np.isfinite(teacher[days.history_train]).all(),'verified teacher required')
    teacher_hash=content(teacher[days.history_train])
    timing=dict(separation_forward_seconds=0.,separation_backward_seconds=0.,separation_updates=0)
    binding = dict(teacher=teacher_hash,plan=plan_hash, arm=arm, seed=seed, sampler=digest(dates),
                   frozen=frozen, config=config)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = DualPath(arm, anchor['state'], seed)
    params = [p for p in model.parameters() if p.requires_grad]
    require(all(not p.requires_grad for p in model.o4.parameters()), 'O4 frozen')
    optimizer = torch.optim.Adam(params, **anchor['adam'])
    require(not optimizer.state and optimizer.param_groups[0]['lr']==.001, 'fresh Adam')
    checkpoint = home/'checkpoint.pt'
    marker = home/'COMPLETE.json'
    trace, cursor, snapshots, seconds = [], 0, {}, 0.
    milestones = config['milestones']
    def receipt(state):
        return dict(binding=binding, step=steps, cumulative_step=4000+steps, frozen=frozen,
                    checkpoint_sha256=sha(checkpoint), snapshots=state['snapshots'],
                    hashes=state['hashes'], seconds=state['seconds'], timing=state['timing'])
    if checkpoint.exists():
        state = load_checkpoint(checkpoint)
        cursor = state['step']
        require(state['binding']==binding and 0 < cursor <= steps, 'checkpoint binding/cursor')
        for key in ('model','optimizer','rng','trace','snapshots'):
            require(state['hashes'][key]==state_hash(state[key]), 'checkpoint content '+key)
        trace, snapshots, seconds = state['trace'], state['snapshots'], state['seconds']
        timing = state['timing']
        require(len(trace)==cursor and all(row['step']==j+1 and row['sampler']==digest(dates[j])
                for j,row in enumerate(trace)), 'persisted sampler cursor')
        require(set(snapshots)=={str(m) for m in milestones if m<=cursor}, 'snapshot coverage')
        for m,h in snapshots.items():
            path = home/'eval_snapshots'/f'step{int(m):04d}.pt'
            require(sha(path)==h and load_checkpoint(path)['frozen']==frozen, 'snapshot identity')
        model.load_state_dict(state['model'], strict=True)
        require(state_hash(model.o4.state_dict())==frozen, 'frozen O4 checkpoint content')
        optimizer.load_state_dict(state['optimizer'])
        require(all(tuple(optimizer.param_groups[0][k])==tuple(v) if k=='betas' else optimizer.param_groups[0][k]==v
                    for k,v in anchor['adam'].items()), 'resumed Adam options')
        require(len(optimizer.state)==len(params) and all(float(s['step'])==cursor for s in optimizer.state.values()),
                'resumed Adam counters')
        restore_rng(state['rng'])
        if marker.exists():
            require(cursor==steps and read(marker)==receipt(state), 'COMPLETE/checkpoint mismatch')
            return receipt(state)
    else:
        require(not marker.exists(), 'COMPLETE without checkpoint')
        home.mkdir(parents=True, exist_ok=True)
        snapshots['0'] = save_snapshot(home,model,0,binding)
    start = time.perf_counter()
    model.train()
    for i in range(cursor,steps):
        step = i+1
        ids = dates[i]
        sampled = step in (1,3,steps) or step%50==0
        optimizer.zero_grad(set_to_none=True)
        batch=inputs(days,features,ids)
        extra=None
        aux={}
        if arm=='H2':
            pred,features_h=model(*batch,latents=True)
            mark=time.perf_counter()
            sep,corr,guard,low=separation(features_h)
            timing['separation_forward_seconds']+=time.perf_counter()-mark
            extra=LAMBDA_SEP*sep
            aux=dict(separation=float(sep.detach()),corr_sq=corr.detach().tolist(),
                     low_variance_fraction=low.tolist(),variance_guard=float(guard.detach()))
        elif arm=='H4':
            pred,online_teacher=model(*batch,baseline=True)
            cached=torch.as_tensor(teacher[ids])
            require(torch.allclose(online_teacher,cached,rtol=0,atol=1e-6),'H4 teacher input/sample mismatch')
            departure=(pred-cached).abs()
            anchor_loss=departure.mean()
            extra=LAMBDA_ANCHOR*anchor_loss
            aux=dict(anchor=float(anchor_loss.detach()),teacher_mae_targets=departure.detach().mean((0,1)).tolist())
        else:
            pred=model(*batch)
        errors=(pred-torch.as_tensor(days.y[ids])).abs()
        w=torch.as_tensor(weights[ids],dtype=torch.float32)
        weights_by_target=(errors.mean(1)*w[:,None]).mean(0)
        supervised=(errors.mean((1,2))*w).mean()
        loss=supervised if extra is None else supervised+extra
        require(torch.isfinite(loss).item(),'finite H loss')
        if arm=='H2':
            require(bool(torch.isfinite(corr).all()) and all(v<1 for v in aux['low_variance_fraction']),
                    'H2 collapsed latent branch or nonfinite correlation')
        probe=gradients(weights_by_target,model,params) if sampled else None
        before=[p.detach().clone() for p in params] if sampled else []
        if sampled and extra is not None:
            a=grad_norm(torch.autograd.grad(supervised,params,retain_graph=True,allow_unused=True))
            b=grad_norm(torch.autograd.grad(extra,params,retain_graph=True,allow_unused=True))
            require(np.isfinite([a,b]).all(),'finite H auxiliary gradients')
            probe.update(supervised_grad_norm=a,weighted_aux_grad_norm=b,
                         aux_grad_fraction=b/max(a+b,1e-12))
        if arm=='H2':
            mark=time.perf_counter()
            extra.backward(retain_graph=True)
            timing['separation_backward_seconds']+=time.perf_counter()-mark
            timing['separation_updates']+=1
            supervised.backward()
        else:
            loss.backward()
        norm=grad_norm([p.grad for p in params])
        require(np.isfinite(norm) and all(p.grad is None for p in model.o4.parameters()),
                'finite trainable gradients / frozen O4')
        optimizer.step()
        if probe is not None:
            probe['relative_updates']={name:float((p.detach()-v).norm())/max(float(v.norm()),1e-12)
                for (name,p),v in zip(((n,p) for n,p in model.named_parameters() if p.requires_grad),before)}
        trace.append(dict(step=step,loss=float(loss.detach()),supervised=float(supervised.detach()),
                          weighted_aux=float(extra.detach()) if extra is not None else 0.,
                          unweighted=float(errors.detach().mean()),sampler=digest(ids),grad_norm=norm,
                          probe=probe,auxiliary=aux))
        if step in milestones or step%50==0 or step in (steps,interrupt):
            require(state_hash(model.o4.state_dict())==frozen, 'O4 state drift')
        if step in milestones:
            snapshots[str(step)] = save_snapshot(home,model,step,binding)
        if step%50==0 or step in (steps,interrupt):
            state = dict(binding=binding, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rng=rng_state(), trace=trace, snapshots=snapshots, step=step,
                         seconds=seconds+time.perf_counter()-start,timing=timing)
            state['hashes'] = {k:state_hash(state[k]) for k in ('model','optimizer','rng','trace','snapshots')}
            atomic_checkpoint(checkpoint,state)
        if step==interrupt:
            raise InterruptedError('acceptance-only interruption after persisted update')
    result = receipt(load_checkpoint(checkpoint))
    write_json(marker,result)
    return result


