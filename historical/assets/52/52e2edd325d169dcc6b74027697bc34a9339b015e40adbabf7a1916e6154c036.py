import hashlib
import os
import random
import time

import numpy as np
import torch
from torch import nn

from h96_data import read, require, sha

ARMS = ("F0", "F1", "F2", "W0", "W1", "W2")
TASKS = [(arm, seed) for arm in ARMS for seed in (42, 3407)]
CONFIG = dict(steps=2000, batch=40, enhanced=6, width=16, lr=.001, threads=2,
              checkpoint_every=50, lightgbm_trees=250)

class DirectTCN(nn.Module):
    def __init__(self, n_features, width):
        super().__init__()
        self.weather = nn.Conv1d(n_features, width, 1)
        self.history = nn.Sequential(nn.Conv1d(3, width, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(width, width, 5, padding=4, dilation=2))
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d)
                                    for d in (1, 2, 4, 8, 16, 32))
        self.fusion = nn.Sequential(nn.Conv1d(2*width, width, 1), nn.ReLU(),
                                    nn.Conv1d(width, 3, 1))
        self.auxiliary = nn.Conv1d(width, 3, 1)

    def encode_weather(self, weather):
        state = self.weather(weather.transpose(1, 2))
        for block in self.blocks:
            state = state + torch.relu(block(state))
        return state

    def forward(self, weather, history):
        ew = self.encode_weather(weather)
        eh = self.history(history.transpose(1, 2))
        return self.fusion(torch.cat([ew, eh], dim=1)).transpose(1, 2)

    def weather_only(self, weather):
        return self.auxiliary(self.encode_weather(weather)).transpose(1, 2)

def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()

def restore_rng(states):
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])

def digest(*arrays):
    return hashlib.sha256(b"".join(np.asarray(a, dtype="<i8").tobytes() for a in arrays)).hexdigest()

def schedule(days, arm, seed, steps, config):
    batch, enhanced = config["batch"], config["enhanced"]
    rng_real, rng_days, rng_draw, rng_natural = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    train = days.history_train
    real = rng_real.choice(train, (steps, batch - enhanced), replace=True)
    if arm.endswith("0"):
        suppl = rng_natural.choice(train, (steps, enhanced), replace=True)
        return real, suppl, np.full_like(suppl, -1)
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
    supp = date if arm.endswith("0") else days.cold[date]
    target = synth[date, draw] if arm.endswith("2") else y[supp]
    main = (x[real], y[real], y[days.previous[real]])
    supplemental = (x[supp], target, None if arm.startswith("W") else y[days.previous[supp]])
    return main, supplemental

def losses(model, main, supplemental):
    x, y, h = main
    sx, sy, sh = supplemental
    if sh is None:
        main_loss = (model(x, h) - y).abs().mean()
        supplemental_loss = (model.weather_only(sx) - sy).abs().mean()
    else:
        p, sp = model(torch.cat((x, sx)), torch.cat((h, sh))).split([len(x),len(sx)])
        main_loss = (p-y).abs().mean()
        supplemental_loss = (sp-sy).abs().mean()
    total = (len(x)*main_loss + len(sx)*supplemental_loss)/(len(x)+len(sx))
    return total, main_loss, supplemental_loss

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
    model = DirectTCN(days.x.shape[-1], config["width"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    start, elapsed, trace = 0, 0., []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        require(state["binding"] == binding and state["initial"] == initial, "checkpoint identity")
        start, elapsed, trace = state["step"], state["seconds"], state["trace"]
        require(len(trace) == start, "trace cursor")
        require(0 < start <= steps, "invalid sampler cursor")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    tensors = tuple(torch.from_numpy(a) for a in (days.x, days.y, days.aug_y))
    began = time.perf_counter()
    for step in range(start, steps):
        main, supplemental = batch_at(days, arm, tensors, selection, step)
        optimizer.zero_grad(set_to_none=True)
        loss, primary, extra = losses(model, main, supplemental)
        require(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        cursor = step + 1
        trace.append([cursor, loss.item(), primary.item(), extra.item(), gradient_norm.item()])
        if cursor == steps or cursor % config["checkpoint_every"] == 0 or cursor == interrupt:
            atomic_checkpoint(checkpoint, dict(binding=binding, model=model.state_dict(),
                              optimizer=optimizer.state_dict(), rng=rng_state(), step=cursor,
                              initial=initial, trace=trace, seconds=elapsed + time.perf_counter() - began))
        if cursor == interrupt:
            raise InterruptedError("synthetic interruption after persisted step")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    exposure = np.zeros((len(days.cold), len(days.draw)), dtype=int)
    if not arm.endswith("0"):
        np.add.at(exposure, (date.ravel(), draw.ravel()), 1)
    receipt = dict(binding=binding, step=steps, checkpoint_sha256=sha(checkpoint), initialization=initial,
                   train_seconds=state["seconds"], real_exposures=int(real.size),
                   enhanced_exposures=int(date.size),
                   effective_cold_draw_exposure=exposure.tolist() if arm.endswith("2") else None,
                   parameters=sum(p.numel() for p in model.parameters()), main_schedule=digest(real),
                   cold_date_exposure=exposure.sum(1).tolist(),
                   shared_input_schedule=digest(real, date))
    write_json(complete, receipt)
    return receipt

def predict(days, path, config, ids, mode="full"):
    model = DirectTCN(days.x.shape[-1], config["width"])
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(days.x[ids])
        h = torch.from_numpy(days.history(ids)) if mode != "aux" else None
        if mode == "weather_mean":
            x = torch.zeros_like(x)
        if mode == "history_mean":
            h = torch.zeros_like(h)
        z = torch.cat([model.weather_only(x[i:i+16]) if mode == "aux" else
                       model(x[i:i+16], h[i:i+16]) for i in range(0, len(ids), 16)]).numpy()
    return z * days.yscale + days.ymean
