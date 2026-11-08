"""Full VE predictor-corrector sampler."""
from contextlib import contextmanager
import torch
from classifier import guidance, cold_logit
from sde import normal

@contextmanager
def frozen(model):
    flags = [p.requires_grad for p in model.parameters()]
    training = model.training
    try:
        model.eval().requires_grad_(False)
        yield
    finally:
        model.train(training)
        for p,flag in zip(model.parameters(),flags):
            p.requires_grad_(flag)


def modality_norm(values):
    x,y = values
    return torch.stack([x.norm(),*(y[...,i].norm() for i in range(3))])


@torch.no_grad()
def sample(model,classifier,schedule,batch,seed,strength,trace=False,shapes=((24,8),(96,3)),generator=None,initial_observer=None):
    if strength not in {0,5,10}:
        raise ValueError("Use a preregistered guidance strength")
    device = schedule.grid.device
    rng = generator if generator is not None else torch.Generator(device=device).manual_seed(seed)
    state = tuple(50*torch.randn((batch,n,c),device=device,generator=rng)
                  for n,c in shapes)
    if initial_observer is not None:
        initial_observer(state)
    diagnostics = []
    with frozen(model),frozen(classifier):
        for index in reversed(range(schedule.steps)):
            time = schedule.grid[index].expand(batch)
            delta = schedule.variance_delta[index]
            for corrector in (True,False):
                base = model(*state,time)
                if strength:
                    grad,prob = guidance(classifier,state)
                    score = tuple(s+strength*g for s,g in zip(base,grad))
                else:
                    score = base
                    if trace:
                        prob = cold_logit(classifier,state).sigmoid()
                        grad = tuple(torch.zeros_like(z) for z in state)
                if trace and not corrector:
                    norms = modality_norm(base)
                    gn = modality_norm(grad)
                    diagnostics.append(torch.cat((time[:1],prob.mean()[None],norms,gn,
                                                  strength*gn/norms.clamp_min(1e-12),
                                                  torch.stack([z.min() for z in state]),
                                                  torch.stack([z.max() for z in state]))))
                if corrector:
                    noise = tuple(normal(z,rng) for z in state)
                    ns = torch.cat([z.flatten(1) for z in noise],1).norm(dim=1).mean()
                    gs = torch.cat([z.flatten(1) for z in score],1).norm(dim=1).mean()
                    step = 2*(.2*ns/gs.clamp_min(1e-5)).square()
                    state = tuple(z+step*s+(2*step).sqrt()*n for z,s,n in zip(state,score,noise))
                else:
                    mean = tuple(z+delta*s for z,s in zip(state,score))
                    state = tuple(z+delta.sqrt()*normal(z,rng) for z in mean) if index else mean
        if not all(z.isfinite().all() for z in state):
            raise FloatingPointError("Nonfinite VE output")
        if diagnostics and not torch.stack(diagnostics).isfinite().all():
            raise FloatingPointError("Nonfinite VE trace")
    return state,torch.stack(diagnostics) if diagnostics else None
