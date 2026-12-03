"""P0--P6 process adapters. Inputs are already normalized by Train-only transforms.

ProcessModel.base has the unchanged DirectTCN state_dict layout. Load verified A3
weights with model.base.load_state_dict(a3_state); checkpoint identity verification
and inherited optimizer state mapping belong to the production training layer.
Diagnostics are detached tensors replaced on every call, never checkpoint state.
Causality applies to encode_process; the inherited A3 backbone is unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F
try:
    from .h96_fit import DirectTCN
    from .p_state_evolution import StateEvolutionEncoder, masked_states
except ImportError:
    from h96_fit import DirectTCN
    from p_state_evolution import StateEvolutionEncoder, masked_states

ARMS = tuple(f'P{i}' for i in range(7))


class CausalTemporalEncoder(nn.Module):
    """One serial temporal stream, RF=1+2*(1+2+4+8+16+32)=127 hours.

    At output hour t, inputs [max(0,t-126),t] can influence the result.
    All 96 history hours are inside the target hour zero's receptive field.
    Left zero padding represents positions preceding the 120-hour context.
    """
    dilations = (1, 2, 4, 8, 16, 32)
    receptive_field = 127

    def __init__(self, channels):
        super().__init__()
        self.input_projection = nn.Conv1d(channels, 8, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(8, 8, 3, dilation=d) for d in self.dilations)

    def forward(self, inputs):
        hidden = torch.tanh(self.input_projection(inputs.transpose(1, 2)))
        for dilation, block in zip(self.dilations, self.blocks):
            hidden = hidden + torch.tanh(block(F.pad(hidden, (2 * dilation, 0))))
        return hidden.transpose(1, 2)[:, 96:]

class MultiScaleEncoder(nn.Module):
    scales = (1, 6, 24, 72)

    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(6, 8) for _ in self.scales)
        self.fusion = nn.Linear(32, 8)
        self.diagnostics = {}

    def forward(self, process):
        inputs, support = masked_states(process)
        values = inputs[..., :3]
        # Prefix differences provide strictly trailing masked means in O(T).
        sums = F.pad(values.cumsum(1), (0, 0, 1, 0))
        counts = F.pad(support.cumsum(1), (0, 0, 1, 0))
        ends = torch.arange(1, 121, device=values.device)
        features = []
        self.diagnostics = {}
        for scale, projection in zip(self.scales, self.projections):
            starts = (ends - scale).clamp_min(0)
            count = counts[:, ends] - counts[:, starts]
            total = sums[:, ends] - sums[:, starts]
            mean = total / count.clamp_min(torch.finfo(values.dtype).eps)
            coverage = count / scale
            feature = torch.tanh(projection(torch.cat((mean, coverage), -1)))
            features.append(feature)
            self.diagnostics[f'scale_{scale}_activation'] = feature.detach()
        fused = torch.tanh(self.fusion(torch.cat(features, -1)))
        self.diagnostics['multiscale_fused'] = fused.detach()
        return fused[:, 96:]


class ProcessModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'unknown process arm: {arm}')
        self.arm = arm
        self.base = DirectTCN(15, 16, True)
        self.diagnostics = {}
        if arm == 'P0':
            return
        self.adapter = nn.Sequential(nn.Linear(24, 16), nn.ReLU(), nn.Linear(16, 16))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        if arm == 'P1':
            self.daily_encoder = nn.Sequential(nn.Linear(3, 8), nn.Tanh())
        if arm in ('P2', 'P3'):
            self.temporal_encoder = CausalTemporalEncoder(2 if arm == 'P2' else 6)
        if arm in ('P4', 'P6'):
            self.multiscale = MultiScaleEncoder()
        if arm in ('P5', 'P6'):
            self.evolution = StateEvolutionEncoder()
        if arm == 'P6':
            self.fusion = nn.Linear(16, 8)

    def encode_base(self, x, h):
        # Exact DirectTCN.forward operations through its final residual block.
        state = self.base.weather(x.transpose(1, 2))
        if self.base.history is not None:
            state = state + self.base.history(h.transpose(1, 2))
        for block in self.base.blocks:
            state = state + torch.relu(block(state))
        return state.transpose(1, 2)

    def predict_heads(self, h):
        state = h.transpose(1, 2)
        return torch.cat([head(state) for head in self.base.heads], dim=1).transpose(1, 2)

    @staticmethod
    def _validate(process):
        shapes = {'raw_temperature': (120, 1), 'state_hourly': (120, 3),
                  'history_valid_mask': (120,), 'state_support_mask': (120, 3), 'daily': (3,)}
        batch = process['daily'].shape[0]
        for key, shape in shapes.items():
            if not isinstance(process[key], torch.Tensor) or tuple(process[key].shape) != (batch, *shape):
                raise ValueError(f'{key}: expected {(batch, *shape)}')
        for key in ('history_valid_mask', 'state_support_mask'):
            mask = process[key]
            if not bool(torch.isfinite(mask).all() & (mask >= 0).all() & (mask <= 1).all()):
                raise ValueError(f'{key}: support must be finite in [0,1]')

    def encode_process(self, process):
        self._validate(process)
        self.diagnostics = {}
        if self.arm == 'P0':
            return process['daily'].new_zeros((process['daily'].shape[0], 24, 8))
        if self.arm == 'P1':
            z = self.daily_encoder(process['daily']).unsqueeze(1).expand(-1, 24, -1)
        elif self.arm == 'P2':
            raw = process['raw_temperature']
            mask = process['history_valid_mask'].to(raw.dtype).unsqueeze(-1)
            raw = torch.where(mask > 0, raw, torch.zeros_like(raw)) * mask
            z = self.temporal_encoder(torch.cat((raw, mask), -1))
        elif self.arm == 'P3':
            z = self.temporal_encoder(masked_states(process)[0])
        else:
            parts = []
            if self.arm in ('P4', 'P6'):
                parts.append(self.multiscale(process))
                self.diagnostics.update(self.multiscale.diagnostics)
            if self.arm in ('P5', 'P6'):
                parts.append(self.evolution(process))
                self.diagnostics.update(self.evolution.diagnostics)
            z = torch.tanh(self.fusion(torch.cat(parts, -1))) if self.arm == 'P6' else parts[0]
        self.diagnostics['process_hourly'] = z.detach()
        return z

    def forward(self, x, h, process=None, process_off=False):
        hidden = self.encode_base(x, h)
        self.diagnostics = {}
        if self.arm == 'P0' or process_off:
            return self.predict_heads(hidden)
        z = self.encode_process(process).repeat_interleave(4, dim=1)
        delta = self.adapter(torch.cat((hidden, z), -1))
        self.diagnostics['adapter_delta'] = delta.detach()
        return self.predict_heads(hidden + delta)


