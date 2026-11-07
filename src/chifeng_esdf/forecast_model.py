"""One independent causal dilated TCN per power target."""
import torch
from torch import nn
from torch.nn import functional as F

DILATIONS = (1,2,4,8,16,32,64,128)
RECEPTIVE_FIELD = 1+4*sum(DILATIONS)


class CausalResidual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.padding = 2*dilation
        self.convs = nn.ModuleList(nn.Conv1d(32,32,3,dilation=dilation) for _ in range(2))
        self.dropout = nn.Dropout(.1)

    def forward(self, x):
        h = x
        for conv in self.convs:
            h = self.dropout(F.relu(conv(F.pad(h,(self.padding,0)))))
        return F.relu(x+h)


class ForecastTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(15,32,1)
        self.blocks = nn.Sequential(*(CausalResidual(d) for d in DILATIONS))
        self.output = nn.Linear(32,1)

    def sequence(self, x):
        return self.output(self.blocks(self.input(x.transpose(1,2))).transpose(1,2)).squeeze(-1)

    def forward(self, x):
        return self.sequence(x)[:,-1]

