"""WCSL-M0: fixed weather encoder and a native quarter-hour source/load score."""
import math
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

def sigma(t):
    return .01 * torch.exp(math.log(5000) * t)

class Block(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.conv = nn.Conv1d(inputs, width, 3, padding=1)
        self.time = nn.Linear(256, width)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x, t):
        return F.silu(self.norm(self.conv(x)) + self.time(t).unsqueeze(-1))

class M0(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", torch.randn(128)*30)
        widths = [16, 32, 64, 128]
        self.enc = nn.ModuleList(nn.ModuleList(Block(a,b) for a,b in zip([n]+widths,widths))
                                 for n in (16,6))
        self.fusion = nn.Conv1d(256,128,1)
        self.bridge = Block(256,128)
        self.dec = nn.ModuleList(Block(a+b,b) for a,b in zip(widths[:0:-1],widths[-2::-1]))
        self.head = nn.Conv1d(16,3,1)

    def forward(self, weather, state, t, weather_mask, power_mask):
        phase = 2*math.pi*t[:,None]*self.frequencies
        time = torch.cat((phase.sin(), phase.cos()), -1)
        features = []
        for levels, values, mask in zip(self.enc,(weather,state),(weather_mask,power_mask)):
            h = torch.cat((torch.where(mask,values,0.), mask.to(values)),-1).transpose(1,2)
            skips = []
            for i, level in enumerate(levels):
                if i:
                    h = F.avg_pool1d(h,2,ceil_mode=True)
                h = level(h,time)
                skips.append(h)
            features.append(skips)
        x,y = features
        fused = self.fusion(torch.cat((x[-1], F.avg_pool1d(y[-1],4,ceil_mode=True)),1))
        context = fused.repeat_interleave(4,-1)[...,:y[-1].shape[-1]]
        h = self.bridge(torch.cat((y[-1],context),1),time)
        for block,skip in zip(self.dec,reversed(y[:-1])):
            h = block(torch.cat((h.repeat_interleave(2,-1)[...,:skip.shape[-1]],skip),1),time)
        return self.head(h).transpose(1,2)/sigma(t)[:,None,None]

def condition(x, arm):
    if arm not in ("T1","W8"):
        raise ValueError(arm)
    mask = x.isfinite()
    if arm == "T1":
        mask[...,1:] = False
    return torch.where(mask,x,0.),mask

def rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)

def normal(z, generator):
    return torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=generator)

def dsm(model, x, y, arm, index, eps, *, channel_stats=False):
    w,wm = condition(x,arm)
    m = y.isfinite()
    t = torch.linspace(0,1,1000).to(index.device)[index]
    state = torch.where(m,y+sigma(t)[:,None,None]*eps,0.)
    error = (sigma(t)[:,None,None]*model(w,state,t,wm,m)+eps).square()
    sums, counts = torch.where(m,error,0.).sum((0,1)),m.sum((0,1))
    return (sums,counts) if channel_stats else (sums/counts).mean()

@torch.no_grad()
def sample(model, x, arm, seed, observer=None):
    """1000 C/P pairs. Shared Langevin scalar over the three generated channels."""
    w,wm = condition(x,arm)
    g = rng(x.device,seed)
    grid = torch.linspace(0,1,1000)
    scale2 = sigma(grid).square()
    delta = (scale2 - F.pad(scale2[:-1],(1,0))).to(x.device)
    grid = grid.to(x.device)
    z = 50*normal(x.new_empty((len(x),96,3)),g)
    initial_sha = hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest()
    m = torch.ones_like(z,dtype=torch.bool)
    for i in reversed(range(1000)):
        t = grid[i].expand(len(x))
        score = model(w,z,t,wm,m)
        n = normal(z,g)
        h = 2*(.2*n.flatten(1).norm(dim=1).mean() /
               score.flatten(1).norm(dim=1).mean().clamp_min(1e-5)).square()
        z = z+h*score+(2*h).sqrt()*n
        if observer is not None:
            observer(i,"C",w,wm)
        score = model(w,z,t,wm,m)
        z = z+delta[i]*score
        if i:
            z = z+delta[i].sqrt()*normal(z,g)
        if observer is not None:
            observer(i,"P",w,wm)
    if not z.isfinite().all():
        raise FloatingPointError("Nonfinite source/load PC output")
    return z,initial_sha
