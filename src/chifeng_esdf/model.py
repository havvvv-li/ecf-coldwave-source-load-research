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
        for branch, (levels, values, mask) in enumerate(zip(self.enc,(x,self.variables(y)),(mx,my))):
            h = torch.cat((values,mask.to(values)),-1).transpose(1,2)
            if branch == 1:
                h = F.pad(h, ((-y.shape[1]) % 4,0))
            features = []
            for i, level in enumerate(levels):
                if i:
                    h = F.avg_pool1d(h,2,ceil_mode=True)
                h = level(h,time)
                features.append(h)
            skips.append(features)
        fused = self.fusion(torch.cat((skips[0][-1],F.avg_pool1d(skips[1][-1],4,ceil_mode=True)),1))
        outputs = []
        for j, features in enumerate(skips):
            context = fused if j==0 else fused.repeat_interleave(4,-1)[...,:features[-1].shape[-1]]
            h = self.bridge[j](torch.cat((features[-1],context),1),time)
            for block, skip in zip(self.dec[j],reversed(features[:-1])):
                h = block(torch.cat((h.repeat_interleave(2,-1)[...,:skip.shape[-1]],skip),1),time)
            size = x.shape[1] if j==0 else y.shape[1]
            outputs.append(self.head[j](h)[...,-size:].transpose(1,2)/sigma(t)[:,None,None])
        return tuple(outputs)


# Compatibility imports for the v2 synthetic fixtures.
from classifier import Classifier, guidance, cold_logit
from sde import VE, score_loss, sigma
from sampler import frozen, sample

