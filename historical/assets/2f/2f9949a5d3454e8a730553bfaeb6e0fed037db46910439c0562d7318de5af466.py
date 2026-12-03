"""Small gated causal weather-state recurrence; no power inputs or fitted transforms."""
import torch
from torch import nn


def masked_states(process):
    state = process['state_hourly']
    history = process['history_valid_mask'].to(state.dtype).unsqueeze(-1)
    support = process['state_support_mask'].to(state.dtype) * history
    # where also suppresses nonfinite neutral fills at unsupported positions.
    values = torch.where(support > 0, state, torch.zeros_like(state)) * support
    return torch.cat((values, support), dim=-1), support


class StateEvolutionEncoder(nn.Module):
    """s_t=a_t*s_(t-1)+(1-a_t)*u_t; invalid hours retain state exactly."""
    def __init__(self):
        super().__init__()
        self.candidate = nn.Linear(6, 8)
        self.retention = nn.Linear(14, 8)
        self.diagnostics = {}

    def forward(self, process):
        inputs, support = masked_states(process)
        state = inputs.new_zeros(inputs.shape[0], 8)
        states, gates = [], []
        for t in range(120):
            current = inputs[:, t]
            candidate = torch.tanh(self.candidate(current))
            gate = torch.sigmoid(self.retention(torch.cat((current, state), -1)))
            valid = (support[:, t].sum(-1, keepdim=True) > 0)
            gate = torch.where(valid, gate, torch.ones_like(gate))
            state = gate * state + (1 - gate) * candidate
            states.append(state)
            gates.append(gate)
        trajectory = torch.stack(states, 1)
        self.diagnostics = {'state_trajectory': trajectory.detach(),
                            'state_warmup': trajectory[:, 95].detach(),
                            'state_retention': torch.stack(gates, 1).detach()}
        return trajectory[:, 96:]
