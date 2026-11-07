"""VE score models at native hourly and quarter-hour resolution."""
import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.conv = nn.Conv1d(inputs, width, 3, padding=1)
        self.time = nn.Linear(256, width)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x, t):
        return F.silu(self.norm(self.conv(x)) + self.time(t).unsqueeze(-1))


class VariableAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(1, 8)
        self.identity = nn.Parameter(torch.randn(3, 8)*.02)
        self.attention = nn.MultiheadAttention(8, 2, batch_first=True)
        self.output = nn.Linear(8, 1)

    def forward(self, y):
        nodes = (self.input(y.unsqueeze(-1))+self.identity).reshape(-1, 3, 8)
        nodes, _ = self.attention(nodes, nodes, nodes, need_weights=False)
        return y+self.output(nodes).reshape_as(y)


class JointDenoiser(nn.Module):
    def __init__(self, variant="M0"):
        super().__init__()
        if variant not in {"M0", "M1"}:
            raise ValueError(variant)
        self.variables = VariableAttention() if variant == "M1" else nn.Identity()
        self.register_buffer("frequencies", torch.randn(128)*30)
        widths = [16,32,64,128]
        self.enc = nn.ModuleList(nn.ModuleList(Block(a,b) for a,b in zip([n]+widths,widths))
                                 for n in (16,6))
        self.fusion = nn.Conv1d(256,128,1)
        self.bridge = nn.ModuleList(Block(256,128) for _ in range(2))
        self.dec = nn.ModuleList(nn.ModuleList(Block(a+b,b) for a,b in zip(widths[:0:-1],widths[-2::-1]))
                                 for _ in range(2))
        self.head = nn.ModuleList(nn.Conv1d(16,n,1) for n in (8,3))

    def forward(self, x, y, t, masks=None):
        mx,my = masks if masks is not None else (torch.ones_like(x),torch.ones_like(y))
        phase = 2*math.pi*t[:,None]*self.frequencies
        time = torch.cat((phase.sin(),phase.cos()), -1)
        skips = []
        for levels, values, mask in zip(self.enc,(x,self.variables(y)),(mx,my)):
            h = torch.cat((values,mask.to(values)),-1).transpose(1,2)
            features = []
            for i, level in enumerate(levels):
                if i:
                    h = F.avg_pool1d(h,2)
                h = level(h,time)
                features.append(h)
            skips.append(features)
        fused = self.fusion(torch.cat((skips[0][-1],F.avg_pool1d(skips[1][-1],4)),1))
        outputs = []
        for j, features in enumerate(skips):
            context = fused if j==0 else fused.repeat_interleave(4,-1)
            h = self.bridge[j](torch.cat((features[-1],context),1),time)
            for block, skip in zip(self.dec[j],reversed(features[:-1])):
                h = block(torch.cat((h.repeat_interleave(2,-1),skip),1),time)
            outputs.append(self.head[j](h).transpose(1,2)/sigma(t)[:,None,None])
        return tuple(outputs)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("log_prior_shift",torch.tensor(0.))
        self.branches = nn.ModuleList(nn.Sequential(
            nn.Conv1d(n,32,3,padding=1),nn.Sigmoid(),nn.Conv1d(32,64,3,padding=1),
            nn.Sigmoid(),nn.AdaptiveMaxPool1d(1)) for n in (16,6))
        self.head = nn.Linear(128,1)

    def forward(self,x,y,t=None,masks=None):
        masks = masks if masks is not None else (torch.ones_like(x),torch.ones_like(y))
        features = [branch(torch.cat((z,m.to(z)),-1).transpose(1,2)).squeeze(-1)
                    for branch,z,m in zip(self.branches,(x,y),masks)]
        return self.head(torch.cat(features,-1)).squeeze(-1)


def sigma(t):
    return .01*torch.exp(math.log(5000)*t)


def normal(z,generator):
    return torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=generator)


class VE(nn.Module):
    steps = 1000

    def __init__(self):
        super().__init__()
        grid = torch.linspace(0,1,self.steps)
        scales = sigma(grid)
        self.register_buffer("grid",grid)
        self.register_buffer("variance_delta",scales.square()-F.pad(scales[:-1].square(),(1,0)))

    def time(self,index):
        return self.grid[index]

    def noise(self,clean,index,generator,masks):
        scale = sigma(self.time(index))[:,None,None]
        eps = tuple(normal(z,generator) for z in clean)
        return tuple(torch.where(m,z+scale*e,0.) for z,e,m in zip(clean,eps,masks)),eps


def score_loss(pred,eps,masks,t,per_day=False):
    terms = []
    for s,e,m in zip(pred,eps,masks):
        error = (sigma(t)[:,None,None]*s+e).square()
        if per_day:
            terms.append(torch.where(m,error,0.).sum((1,2))/m.sum((1,2)))
        else:
            terms.append(error[m].mean())
    return (terms[0]+terms[1])*.5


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


def cold_logit(classifier,state):
    return classifier(*state)-classifier.log_prior_shift


def guidance(classifier,state):
    with torch.enable_grad():
        values = tuple(z.detach().requires_grad_() for z in state)
        logits = cold_logit(classifier,values)
        grad = torch.autograd.grad(F.logsigmoid(logits).sum(),values)
    return grad,logits.detach().sigmoid()


def modality_norm(values):
    x,y = values
    return torch.stack([x.norm(),*(y[...,i].norm() for i in range(3))])


@torch.no_grad()
def sample(model,classifier,schedule,batch,seed,strength,trace=False):
    if strength not in {0,5,10}:
        raise ValueError("Use a preregistered guidance strength")
    device = schedule.grid.device
    rng = torch.Generator(device=device).manual_seed(seed)
    state = tuple(50*torch.randn((batch,n,c),device=device,generator=rng)
                  for n,c in ((24,8),(96,3)))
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
