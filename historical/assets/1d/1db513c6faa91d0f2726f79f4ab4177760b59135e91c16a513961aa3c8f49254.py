"""Frozen standardized Train-only teacher archive. Creation is preparation only."""
import json
from pathlib import Path
import numpy as np
import torch
from h96_data import require, sha
from h96_fit import DirectTCN, rng_state, restore_rng
from p_train import state_hash
from runtime import write_json

def ensure_cache(days, seed, a3checkpoint, cache_dir, create=False):
    ids = np.asarray(days.history_train, dtype=np.int64)
    require(len(ids) == 262 and len(np.unique(ids)) == 262, 'teacher requires Train262')
    require(np.isin(ids, days.domains['Train']).all(), 'teacher Train only')
    path = Path(cache_dir) / f'teacher-S{seed}.npz'
    meta_path = path.with_suffix('.json')
    identity = dict(version=1, seed=int(seed), anchor_sha256=sha(Path(a3checkpoint)),
        ids=ids.tolist(), train_only=True, standardized=True, projection='none',
        shape=[262,96,3], dtype='float32',
        inputs_sha256=state_hash((days.x[ids], days.history(ids))),
        day_ids_sha256=state_hash(np.asarray(days.dates).astype(str)))
    if not path.exists():
        require(create and not meta_path.exists(), 'missing frozen teacher cache; preparation required')
        previous = rng_state()
        try:
            anchor = torch.load(a3checkpoint, map_location='cpu', weights_only=False)
            require(anchor['step'] == 2000, 'teacher A3 step2000')
            teacher = DirectTCN(15,16,True)
            teacher.load_state_dict(anchor['model'], strict=True)
            teacher.requires_grad_(False); teacher.eval()
            with torch.inference_mode():
                values = np.concatenate([teacher(torch.as_tensor(days.x[b]),
                    torch.as_tensor(days.history(b))).numpy() for b in
                    (ids[i:i+16] for i in range(0,len(ids),16))]).astype(np.float32)
        finally:
            restore_rng(previous)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            np.savez(f, values=values, ids=ids)
        write_json(meta_path, dict(identity, sha256=sha(path), values_sha256=state_hash(values)))
    require(meta_path.exists(), 'teacher metadata missing')
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    require({k:v for k,v in metadata.items() if k not in ('sha256','values_sha256')} == identity, 'teacher identity changed')
    require(sha(path) == metadata['sha256'], 'teacher cache SHA changed')
    with np.load(path, allow_pickle=False) as data:
        values, stored_ids = data['values'], data['ids']
        require(np.array_equal(ids,stored_ids) and values.shape == (262,96,3)
                and values.dtype == np.float32 and np.isfinite(values).all(), 'teacher cache content')
        full = np.full((len(days.x),96,3), np.nan, dtype=np.float32)
        full[ids] = values
    return dict(values=full, ids=ids, sha256=metadata['sha256'], metadata=metadata, path=str(path.resolve()))

def validate_cache(days, cache, seed, anchor):
    require(isinstance(cache,dict), 'teacher cache dict required')
    ids = np.asarray(days.history_train)
    require(np.array_equal(cache['ids'],ids), 'teacher ids changed')
    m = cache['metadata']
    require(m['seed'] == seed and m['anchor_sha256'] == sha(Path(anchor)) and
        m['inputs_sha256'] == state_hash((days.x[ids],days.history(ids))) and
        m['train_only'] and m['standardized'] and m['ids'] == ids.tolist() and
        cache['sha256'] == m['sha256'] and state_hash(cache['values'][ids]) == m['values_sha256'], 'teacher binding changed')
    require(cache['values'].shape == (len(days.x),96,3) and
        np.isfinite(cache['values'][ids]).all(), 'teacher values invalid')
    return dict(sha256=cache['sha256'], metadata=m,
                values_sha256=state_hash(cache['values'][ids]))
