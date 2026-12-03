"""Strict A3 continuation. No data loading or approval bypass lives here."""
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch

from ca import TRAIN
from cold_weights import date_plan
from h96_data import require, read, sha
from h96_fit import atomic_checkpoint, digest, rng_state, restore_rng
from p_models import ProcessModel
from runtime import canonical, write_json

PROCESS_KEYS = ('raw_temperature', 'state_hourly', 'history_valid_mask', 'state_support_mask', 'daily')


def state_hash(value):
    """Stable nested tensor/Adam/RNG digest, independent of torch serialization."""
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().contiguous().numpy()
            visit(a)
        elif isinstance(v, np.ndarray):
            h.update(str((v.dtype.str, v.shape)).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=lambda k: (str(type(k)), str(k))):
                visit(k); visit(v[k])
        elif isinstance(v, (tuple, list)):
            h.update(type(v).__name__.encode())
            for item in v: visit(item)
        else:
            h.update((type(v).__name__ + ':' + repr(v) + ';').encode())
    visit(value)
    return h.hexdigest()


def model_hash(model):
    return state_hash(model.state_dict() if hasattr(model, 'state_dict') else model)


def optimizer_hash(optimizer):
    return state_hash(optimizer.state_dict() if hasattr(optimizer, 'state_dict') else optimizer)


def initialize(arm, seed, a3checkpoint):
    anchor = torch.load(a3checkpoint, map_location='cpu', weights_only=False)
    require(anchor['step'] == 2000, 'A3 anchor must be step 2000')
    # Torch construction consumes only an isolated, deterministic arm stream.
    salt = int(hashlib.sha256((str(seed) + ':' + arm).encode()).hexdigest()[:15], 16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(salt)
        model = ProcessModel(arm)
    model.base.load_state_dict(anchor['model'], strict=True)
    optimizer = torch.optim.Adam(model.base.parameters(), lr=.001)
    optimizer.load_state_dict(anchor['optimizer'])
    require(len(optimizer.param_groups) == 1, 'A3 Adam requires one base parameter group')
    require(optimizer.param_groups[0]['lr'] == .001, 'A3 learning rate')
    base_ids = {id(p) for p in model.base.parameters()}
    extra = [p for p in model.parameters() if id(p) not in base_ids]
    if extra:
        inherited = {k: v for k, v in optimizer.param_groups[0].items() if k != 'params'}
        optimizer.add_param_group(dict(inherited, params=extra))
    restore_rng(anchor['rng'])
    return model, optimizer


def _context(days, features, weights, arm, seed, config, plan_sha, anchor):
    cfg = dict(TRAIN, **config)
    require(0 < cfg['steps'] <= 2000 and cfg['batch'] == 40 and cfg['lr'] == .001,
            'fixed continuation budget/batch/lr')
    full = date_plan(days, 'A3', seed, 4000)
    require(np.array_equal(full[:2000], date_plan(days, 'A3', seed, 2000)), 'historical sampler prefix')
    dates = full[2000:2000 + cfg['steps']]
    require(dates.shape == (cfg['steps'], 40), 'sampler shape')
    require(np.isin(dates, days.history_train).all(), 'only legal Train targets')
    weights = np.asarray(weights)
    require(np.isfinite(weights).all() and (weights > 0).all(), 'finite positive A3 weights')
    binding = dict(plan=plan_sha, arm=arm, seed=seed, steps=cfg['steps'], config=cfg,
                   sampler=digest(dates), full_sampler=digest(full),
                   weights=hashlib.sha256(np.asarray(weights, dtype='<f8').tobytes()).hexdigest(),
                   anchor_sha256=sha(Path(anchor)),
                   inputs=state_hash((days.x, days.y, days.history(np.unique(dates)),
                                      {k: features[k] for k in PROCESS_KEYS})))
    return cfg, dates, binding


def _load(home, binding, model, optimizer, initial, dates):
    state = torch.load(home / 'checkpoint.pt', map_location='cpu', weights_only=False)
    require(state['binding'] == binding and state['initial'] == initial, 'P checkpoint binding/initial')
    cursor = state['step']
    require(type(cursor) is int and 0 < cursor <= binding['steps'], 'P sampler cursor')
    require(state['cumulative_step'] == 2000 + cursor and len(state['trace']) == cursor, 'P trace cursor')
    for i, row in enumerate(state['trace']):
        require(row['step'] == i + 1 and row['sampler'] == digest(dates[i]), 'P trace sampler')
        require(np.isfinite(row['loss']) and np.isfinite(row['grad_norm']), 'P trace finite')
    for key in ('model', 'optimizer', 'rng', 'trace'):
        require(state_hash(state[key]) == state['hashes'][key], 'P corrupted ' + key)
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    require(len(optimizer.state) == sum(len(g['params']) for g in optimizer.param_groups), 'P missing Adam parameter state')
    for p, item in optimizer.state.items():
        for key in ('exp_avg', 'exp_avg_sq'):
            require(key in item and item[key].shape == p.shape and torch.isfinite(item[key]).all().item(), 'P Adam state')
        require(torch.isfinite(torch.as_tensor(item['step'])).all().item() and float(item['step']) >= cursor,
                'P Adam update cursor')
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), 'P model finite')
    restore_rng(state['rng'])  # validates the actual Python/NumPy/Torch state formats
    return state


def _receipt(state, checkpoint):
    return dict(binding=state['binding'], step=state['step'], cumulative_step=2000 + state['step'],
                checkpoint_sha256=sha(checkpoint), initial=state['initial'],
                parameters=state['parameters'], seconds=state['seconds'],
                sampler=state['binding']['sampler'], model_sha256=state['hashes']['model'],
                optimizer_sha256=state['hashes']['optimizer'])


def validate_resume(days, features, weights, home, arm, seed, config, plan_sha, a3checkpoint):
    """Read-only checkpoint/completion validation; preserves the caller's RNG."""
    previous = rng_state()
    try:
        _, dates, binding = _context(days, features, weights, arm, seed, config, plan_sha, a3checkpoint)
        model, optimizer = initialize(arm, seed, a3checkpoint)
        state = _load(Path(home), binding, model, optimizer, model_hash(model), dates)
        receipt = _receipt(state, Path(home) / 'checkpoint.pt')
        if (Path(home) / 'COMPLETE.json').exists():
            require(state['step'] == binding['steps'] and read(Path(home) / 'COMPLETE.json') == receipt,
                    'P completed receipt mismatch')
        return receipt
    finally:
        restore_rng(previous)


def fit(days, features, weights, home, arm, seed, config, plan_sha, a3checkpoint, interrupt=None):
    home = Path(home)
    cfg, dates, binding = _context(days, features, weights, arm, seed, config, plan_sha, a3checkpoint)
    if (home / 'COMPLETE.json').exists():
        return validate_resume(days, features, weights, home, arm, seed, config, plan_sha, a3checkpoint)
    model, optimizer = initialize(arm, seed, a3checkpoint)
    initial = model_hash(model)
    start, seconds, trace = 0, 0., []
    checkpoint = home / 'checkpoint.pt'
    if checkpoint.exists():
        state = _load(home, binding, model, optimizer, initial, dates)
        start, seconds, trace = state['step'], state['seconds'], state['trace']
    home.mkdir(parents=True, exist_ok=True)
    X, Y = torch.as_tensor(days.x), torch.as_tensor(days.y)
    W = torch.as_tensor(weights, dtype=torch.float32)
    process = {k: torch.as_tensor(features[k], dtype=torch.float32) for k in PROCESS_KEYS}
    began = time.perf_counter()
    model.train()
    for i in range(start, cfg['steps']):
        ids = dates[i]
        optimizer.zero_grad(set_to_none=True)
        pred = model(X[ids], torch.as_tensor(days.history(ids)), {k: v[ids] for k, v in process.items()})
        day_loss = (pred - Y[ids]).abs().mean((1, 2))
        loss = (day_loss * W[ids]).mean()
        require(torch.isfinite(loss).item(), 'P finite weighted loss')
        loss.backward()
        norms = {}
        for name, p in model.named_parameters():
            if p.grad is not None:
                group = name.split('.')[0]
                norms[group] = norms.get(group, 0.) + p.grad.square().sum().item()
        grad = sum(norms.values()) ** .5
        require(np.isfinite(grad), 'P finite gradient')
        optimizer.step()
        cursor = i + 1
        # Step 3 is an engineering activation check: a zero final projection can
        # legitimately block upstream encoder gradients on the first update.
        # These norms are measured by backward BEFORE optimizer.step (above).
        sampled = cursor in (1, 3, cfg['steps']) or cursor % cfg['gradient_diagnostic_every'] == 0
        trace.append(dict(step=cursor, cumulative_step=2000 + cursor, loss=loss.item(),
                          unweighted=day_loss.mean().item(), grad_norm=grad, sampler=digest(ids),
                          diagnostic_sampled=sampled,
                          gradients={k: v ** .5 for k, v in norms.items()} if sampled else None))
        if cursor % 50 == 0 or cursor == cfg['steps'] or cursor == interrupt:
            state = dict(binding=binding, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rng=rng_state(), trace=trace, step=cursor, cumulative_step=2000 + cursor,
                         initial=initial, parameters=sum(p.numel() for p in model.parameters()),
                         seconds=seconds + time.perf_counter() - began)
            state['hashes'] = {k: state_hash(state[k]) for k in ('model', 'optimizer', 'rng', 'trace')}
            atomic_checkpoint(checkpoint, state)
        if cursor == interrupt:
            raise InterruptedError('synthetic interruption after persisted step')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    receipt = _receipt(state, checkpoint)
    write_json(home / 'COMPLETE.json', receipt)
    return receipt
