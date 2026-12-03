import torch
from torch import nn

from popt_models import build_model

ARMS = ('S1', 'S2', 'S3-Static', 'S3-Dynamic')
SEEDS = (42, 3407)


def adapter(width):
    net = nn.Sequential(nn.Linear(24, width), nn.ReLU(), nn.Linear(width, 16))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class SO4(nn.Module):
    def __init__(self, arm, anchor, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.o4 = build_model('O4')
            self.o4.load_state_dict(anchor, strict=True)
            self.o4.requires_grad_(False).eval()
            widths = [48] if arm == 'S1' else [16] * 3
            self.adapters = nn.ModuleList(adapter(width) for width in widths)
            if arm.startswith('S3'):
                self.contexts = nn.Parameter(torch.zeros(3, 8))
                self.routers = nn.ModuleList(
                    nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1))
                    for _ in range(3))
                for router in self.routers:
                    nn.init.zeros_(router[-1].weight)
                    nn.init.zeros_(router[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.o4.eval()
        return self

    def gates(self, hourly):
        state = hourly * (1. if self.arm == 'S3-Dynamic' else 0.)
        return torch.cat([router(state + self.contexts[k]).sigmoid()
                          for k, router in enumerate(self.routers)], dim=-1)

    def forward(self, x, history, process, off=False, diagnostic=False):
        with torch.no_grad():
            base = self.o4.encode_base(x, history)
            hourly = self.o4.encode_process(process)
            common = torch.cat((base, hourly.repeat_interleave(4, dim=1)), dim=-1)
            hidden = base + self.o4.adapter(common)
        if off:
            return self.o4.predict_heads(hidden)
        gates = self.gates(hourly) if hasattr(self, 'routers') else None
        raw = [module(common) for module in self.adapters]
        residuals = raw * 3 if self.arm == 'S1' else raw
        applied = residuals if gates is None else [
            delta * gates[..., k:k+1].repeat_interleave(4, dim=1)
            for k, delta in enumerate(residuals)]
        heads = self.o4.base.heads
        result = torch.cat([head((hidden + delta).transpose(1, 2))
                            for head, delta in zip(heads, applied)], dim=1).transpose(1, 2)
        if not diagnostic:
            return result
        baseline = self.o4.predict_heads(hidden)
        ungated = torch.cat([head((hidden + delta).transpose(1, 2))
                             for head, delta in zip(heads, residuals)], dim=1).transpose(1, 2)
        return result, dict(baseline=baseline, ungated=ungated, hourly=hourly,
                            residual=torch.stack(applied, dim=2),
                            gates=gates if gates is not None else torch.ones_like(hourly[..., :3]))


def fairness():
    rows = []
    for arm, params, mac in [('S1', 1984, 1920), ('S2', 2016, 1920),
                             ('S3-Static', 2283, 1920), ('S3-Dynamic', 2283, 1920)]:
        router = 24 * 3 * (8 * 8 + 8) if arm.startswith('S3') else 0
        rows.append(dict(arm=arm, added_parameters=params, frozen_parameters=6427,
                         added_linear_MAC_per_day=96 * mac + router))
    return rows


