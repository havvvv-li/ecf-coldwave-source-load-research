import hashlib
import os
import random
import time

import numpy as np
import torch
from torch import nn

from h96_data import read, require, sha

TASKS = [(arm, seed) for arm in "ABCD" for seed in (42, 3407)]
CONFIG = dict(steps=2000, batch=40, enhanced=6, width=16, lr=.001, threads=2,
              checkpoint_every=50, lightgbm_trees=250)

class DirectTCN(nn.Module):
    def __init__(self, n_features, width, history):
        super().__init__()
        self.weather = nn.Conv1d(n_features, width, 1)
        self.history = nn.Conv1d(3, width, 5, padding=2) if history else None
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d)
                                    for d in (1, 2, 4, 8, 16, 32))
        self.heads = nn.ModuleList(nn.Conv1d(width, 1, 1) for _ in range(3))

    def forward(self, weather, history=None):
        state = self.weather(weather.transpose(1, 2))
        if self.history is not None:
            state = state + self.history(history.transpose(1, 2))
        for block in self.blocks:
            state = state + torch.relu(block(state))
        return torch.cat([head(state) for head in self.heads], dim=1).transpose(1, 2)

def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()

def restore_rng(states):
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])

def digest(*arrays):
    return hashlib.sha256(b"".join(np.asarray(a, dtype="<i8").tobytes() for a in arrays)).hexdigest()

def schedule(days, arm, seed, steps, config):
    batch, enhanced = config["batch"], config["enhanced"] if arm in "BC" else 0
    rng_real, rng_days, rng_draw = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    train = days.history_train if arm == "D" else days.domains["Train"]
    real = rng_real.choice(train, (steps, batch - enhanced), replace=True)
    count = steps * enhanced
    date_order = np.concatenate([rng_days.permutation(len(days.cold))
                                 for _ in range((count + 8) // 9)])[:count] if count else np.empty(0, int)
    draw_order = np.empty(count, int)
    for day in range(len(days.cold)):
        positions = np.flatnonzero(date_order == day)
        if positions.size:
            draws = np.concatenate([rng_draw.permutation(len(days.draw))
                                    for _ in range((positions.size + 3) // 4)])
            draw_order[positions] = draws[:positions.size]
    return real, date_order.reshape(steps, enhanced), draw_order.reshape(steps, enhanced)

def batch_at(days, arm, tensors, schedule_, step):
    x, y, synth = tensors
    real, date, draw = [a[step] for a in schedule_]
    ids = np.concatenate((real, days.cold[date]))
    target = torch.cat((y[real], synth[date, draw])) if arm == "C" else y[ids]
    history = y[days.previous[ids]] if arm == "D" else None
    return x[ids], target, history

def atomic_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

def receipt_ok(home, binding):
    receipt = read(home / "COMPLETE.json")
    require(receipt["binding"] == binding and receipt["step"] == binding["steps"],
            f"completion identity mismatch: {home}")
    require(sha(home / "checkpoint.pt") == receipt["checkpoint_sha256"],
            f"completed checkpoint changed: {home}")
    return receipt

def fit(days, home, arm, seed, config, plan_sha, write_json, interrupt=None):
    steps = config["steps"]
    selection = schedule(days, arm, seed, steps, config)
    real, date, draw = selection
    binding = dict(plan=plan_sha, arm=arm, seed=seed, steps=steps, sampler=digest(*selection))
    checkpoint, complete = home / "checkpoint.pt", home / "COMPLETE.json"
    if complete.exists():
        return receipt_ok(home, binding)
    home.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = DirectTCN(days.x.shape[-1], config["width"], arm == "D")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    start, elapsed = 0, 0.
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        require(state["binding"] == binding and state["initial"] == initial, "checkpoint identity")
        start, elapsed = state["step"], state["seconds"]
        require(0 < start <= steps, "invalid sampler cursor")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    tensors = tuple(torch.from_numpy(a) for a in (days.x, days.y, days.aug_y))
    began = time.perf_counter()
    for step in range(start, steps):
        x, y, history = batch_at(days, arm, tensors, selection, step)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x, history) - y).abs().mean()
        require(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        optimizer.step()
        cursor = step + 1
        if cursor == steps or cursor % config["checkpoint_every"] == 0 or cursor == interrupt:
            atomic_checkpoint(checkpoint, dict(binding=binding, model=model.state_dict(),
                              optimizer=optimizer.state_dict(), rng=rng_state(), step=cursor,
                              initial=initial, seconds=elapsed + time.perf_counter() - began))
        if cursor == interrupt:
            raise InterruptedError("synthetic interruption after persisted step")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    exposure = np.zeros((len(days.cold), len(days.draw)), dtype=int)
    np.add.at(exposure, (date.ravel(), draw.ravel()), 1)
    receipt = dict(binding=binding, step=steps, checkpoint_sha256=sha(checkpoint), initialization=initial,
                   train_seconds=state["seconds"], real_exposures=int(real.size),
                   enhanced_exposures=int(date.size), effective_cold_draw_exposure=exposure.tolist() if arm == "C" else None,
                   cold_date_exposure=exposure.sum(1).tolist(),
                   shared_input_schedule=digest(real, date))
    write_json(complete, receipt)
    return receipt

def predict(days, path, history, config, ids):
    model = DirectTCN(days.x.shape[-1], config["width"], history)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(days.x[ids])
        h = torch.from_numpy(days.history(ids)) if history else None
        z = torch.cat([model(x[i:i+16], None if h is None else h[i:i+16])
                       for i in range(0, len(ids), 16)]).numpy()
    return z * days.yscale + days.ymean
