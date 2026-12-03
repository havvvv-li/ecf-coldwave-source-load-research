"""Development-only P-Opt evaluation and independently audited review archives.

Public API: predict(days, features, checkpoint, arm, ids) returns physical-unit
Raw predictions; evaluate_and_archive(...) returns archive_sha256 and timings.
No training is performed. Caller retains the production run's exclusive lock.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid
import zipfile

import numpy as np
import pandas as pd
import torch

import ca
import d1_assets
import h96_fit
from cold_weights import calibrate, SEEDS
from h96_data import TARGETS, project, read, require, sha
from h96_review import metrics, point_rows, csv_file
from runtime import canonical, write_json

ARMS = tuple('O%d' % i for i in range(7))
REFERENCES = ('P0', 'P3', 'P4')
SNAPSHOT_STEPS = (0, 250, 500, 1000, 1500, 2000)
DOMAINS = ('Cold-Val', 'Ordinary Val', 'Train Cold', 'Train high noncold')
FEATURES = ('raw_temperature', 'state_hourly', 'history_valid_mask',
            'state_support_mask', 'daily')
PAIRS = tuple((a, 'A3') for a in ARMS) + (('P3', 'O2'), ('P4', 'O5'),
         ('O2', 'O3'), ('O5', 'O6'), ('O0', 'O2'), ('O0', 'O5'),
         ('O1', 'O2'), ('O4', 'O5'))


def _guard(days, ids):
    ids = np.asarray(ids)
    require(ids.ndim == 1 and ids.size > 0 and ids.dtype.kind in 'iu', 'nonempty integer prediction IDs')
    require(np.all((ids >= 0) & (ids < len(days.dates))) and len(np.unique(ids)) == len(ids), 'prediction IDs')
    allowed = np.unique(np.concatenate([days.domains[k] for k in ('Train', 'Ordinary Val', 'Cold-Val')]))
    dates = days.dates[ids].astype('datetime64[D]')
    require(np.isin(ids, allowed).all() and np.all(dates >= np.datetime64('2022-01-01')) and
            np.all(dates < np.datetime64('2022-12-01')), 'Final Test sealed / development support only')
    prior = days.previous[ids]
    require(np.all(prior >= 0) and np.all(days.dates[prior] == dates - np.timedelta64(1, 'D')),
            'exact previous natural day history')
    return ids


def _features(features, ids):
    result = {}
    for key in FEATURES:
        a = np.asarray(features[key])[ids]
        require(np.isfinite(a).all(), 'nonfinite process feature: ' + key)
        result[key] = torch.as_tensor(a, dtype=torch.float32)
    return result


def _infer(days, features, checkpoint, arm, ids, diagnostic=False):
    ids = _guard(days, ids)  # Before checkpoint loading or history/feature indexing.
    require(arm in ARMS, 'unknown P arm')
    from popt_models import build_model
    with torch.random.fork_rng():
        model = build_model(arm)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    raw, off, evidence = [], [], {}
    with torch.inference_mode():
        for start in range(0, len(ids), 16):
            selected = ids[start:start+16]
            x = torch.as_tensor(days.x[selected], dtype=torch.float32)
            h = torch.as_tensor(days.history(selected), dtype=torch.float32)
            process = _features(features, selected)
            z = model(x, h, process)
            require(tuple(z.shape) == (len(selected), 96, 3) and torch.isfinite(z).all().item(), 'P prediction shape/finite')
            raw.append(z.cpu().numpy())
            if diagnostic:
                # Current fine-tuned backbone, with the entire process residual bypassed.
                off.append(model.base(x, h).cpu().numpy())
                diagnostics = getattr(model, 'diagnostics', {})
                require(isinstance(diagnostics, dict), 'model.diagnostics must be a tensor dictionary')
                for key, value in diagnostics.items():
                    if torch.is_tensor(value):
                        a = value.detach().cpu().numpy()
                        require(np.isfinite(a).all(), 'nonfinite diagnostic: ' + key)
                        evidence.setdefault(key, []).append(a.copy())
    raw = np.concatenate(raw) * days.yscale + days.ymean
    require(np.isfinite(raw).all(), 'finite physical-unit predictions')
    if not diagnostic:
        return raw
    packed = {}
    for key, values in evidence.items():
        # Preserve unfamiliar/scalar/global diagnostics without guessing their axes.
        for batch, value in enumerate(values):
            packed['diagnostic/' + key + '/batch_%03d' % batch] = value
    packed.update(ids=ids, dates=days.dates[ids],
                  state_target_24h=np.asarray(features['state_hourly'])[ids, -24:],
                  state_target_raw_24h=np.asarray(features['state_raw'])[ids, -24:],
                  state_support_target_24h=np.asarray(features['state_support_mask'])[ids, -24:])
    off = np.concatenate(off) * days.yscale + days.ymean
    require(np.isfinite(off).all(), 'finite process-off prediction')
    packed.update(raw=raw, phys=project(raw, days.night[ids]), process_off_raw=off,
                  process_off_phys=project(off, days.night[ids]), process_prediction_delta=raw-off)
    return raw, packed


def predict(days, features, checkpoint, arm, ids):
    return _infer(days, features, checkpoint, arm, ids)


def paired(rows):
    f = pd.DataFrame(rows)
    keys = ['domain', 'seed', 'view', 'group', 'target']
    values = [c for c in f if c not in keys + ['method', 'n']]
    result = []
    for a, b in PAIRS:
        join = f[f.method == a].merge(f[f.method == b], on=keys, validate='one_to_one', suffixes=('_a', '_b'))
        block = join[keys].copy()
        block['contrast'] = a + '-' + b
        for c in values:
            block[c + '_delta'] = join[c + '_a'] - join[c + '_b']
        result.append(block)
    f = pd.concat(result, ignore_index=True)
    avg = f.groupby(['domain', 'view', 'group', 'target', 'contrast'], dropna=False)[
        [c for c in f if c.endswith('_delta')]].mean().reset_index()
    avg['seed'] = 'mean'
    return pd.concat([f, avg], ignore_index=True)


def recompute(path, rows, days, ids, expected):
    """Recompute every reported slice from CSV values, independently of metrics()."""
    f = pd.read_csv(path, float_precision='round_trip')
    require(set(zip(f.method, f.seed)) == set(expected), 'exported method/seed coverage')
    lookup = {(r['method'], r['seed'], r['view'], r['group'], r['target']): r for r in rows}
    require(len(lookup) == len(rows), 'unique metric identities')
    result, checked = [], set()
    for (method, seed), block in f.groupby(['method', 'seed']):
        arrays = {}
        for target in TARGETS:
            b = block[block.target == target].sort_values(['date', 'lead_minutes'])
            require(len(b) == len(ids)*96 and not b.duplicated(['date', 'lead_minutes']).any(), 'point coverage')
            require(np.array_equal(b.date.unique(), np.sort(days.dates[ids].astype(str))), 'point date identity')
            require(np.array_equal(b.lead_minutes.to_numpy().reshape(-1, 96),
                                   np.tile(np.arange(1, 97)*15, (len(ids), 1))), 'point lead identity')
            arrays[target] = b
        truth = np.stack([arrays[t].truth.to_numpy().reshape(-1, 96) for t in TARGETS], -1)
        ordered = np.argsort(days.dates[ids])
        require(np.array_equal(truth, days.power[ids[ordered]]), 'exported truth identity')
        exported_raw = np.stack([arrays[t].raw.to_numpy().reshape(-1, 96) for t in TARGETS], -1)
        exported_phys = np.stack([arrays[t].phys.to_numpy().reshape(-1, 96) for t in TARGETS], -1)
        require(np.array_equal(exported_phys, project(exported_raw, days.night[ids[ordered]])),
                'exported Phys projection identity')
        dates = np.sort(days.dates[ids].astype(str))
        for view in ('raw', 'phys'):
            estimate = np.stack([arrays[t][view].to_numpy().reshape(-1, 96) for t in TARGETS], -1)
            error = estimate-truth
            for key, reference in lookup.items():
                m, s, v, group, target = key
                if (m, s, v) != (method, seed, view):
                    continue
                mask = np.ones(truth.shape[:2], bool)
                if group.startswith('lead_'):
                    mask[:] = False
                    mask[:, int(group[5:9])//15-1] = True
                elif group.endswith('h') and len(group) == 6:
                    mask[:] = False
                    mask[:, int(group[:2])*4:int(group[3:5])*4] = True
                elif group[:4] == '2022':
                    mask &= (dates == group[:10])[:, None]
                if 'effective daylight' in group:
                    mask &= arrays['pv'].pv_effective.to_numpy().reshape(-1, 96).astype(bool)
                observed = {}
                e = error[mask]
                require(reference['n'] == len(e), 'independent slice count')
                if len(e):
                    if target == 'joint':
                        observed['normalized_mae'] = np.mean(np.abs(e)/days.span)
                    else:
                        t = TARGETS.index(target)
                        et = e[:, t]
                        observed.update(mae=np.abs(et).mean(), rmse=np.sqrt(np.mean(et**2)),
                                        bias=et.mean(), normalized_mae=np.abs(et).mean()/days.span[t])
                        whole = mask.all(1)
                        if whole.any():
                            delta = error[whole, :, t]
                            ry = np.diff(truth[whole, :, t], axis=1)
                            rp = np.diff(estimate[whole, :, t], axis=1)
                            ramp = np.abs(ry) > days.ramp[t]
                            levels = np.abs(delta[:, 1:])
                            observed.update(peak_mae=np.abs(estimate[whole, :, t].max(1)-truth[whole, :, t].max(1)).mean(),
                                            energy_mae=np.abs(delta.sum(1)*.25).mean(), ramp_delta_mae=np.abs(rp-ry).mean())
                            if ramp.any():
                                observed['ramp_level_mae'] = levels[ramp].mean()
                            if (~ramp).any():
                                observed['non_ramp_level_mae'] = levels[~ramp].mean()
                for metric, value in observed.items():
                    require(np.isclose(value, reference[metric], rtol=1e-12, atol=1e-8), 'CSV recomputation: '+str(key)+' '+metric)
                for metric in reference.keys() - {'domain', 'method', 'seed', 'view', 'group', 'target', 'n'}:
                    require((reference[metric] is None) == (metric not in observed), 'metric availability: '+metric)
                checked.add(key)
                result.append(dict(domain=reference['domain'], method=method, seed=int(seed), view=view,
                                   group=group, target=target, n=len(e), status='PASS'))
    require(checked == set(lookup), 'all exported metric slices audited')
    return result


def _array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def _prepare_incomplete_review(home, folder, binding):
    """Restart only owned evaluation output; retain all interrupted bytes.

    The owner lives outside the renamed folder, so interruption between rename
    and recreation is recoverable too. The caller holds the production run lock.
    Recovery intent is durable before rename; checkpoints are never touched.
    """
    owner = home/'EVALUATION_STARTED.json'
    identity = dict(status='STARTED', binding=binding)
    if owner.exists():
        require(read(owner) == identity, 'incomplete evaluation ownership mismatch')
    else:
        require(not folder.exists() or not any(folder.iterdir()),
                'incomplete review has no evaluation ownership identity')
        write_json(owner, identity)
    # Finish a prior recovery transaction before considering another restart.
    recoveries = []
    for path in sorted(home.glob('EVALUATION_RECOVERY_*.json')):
        audit = read(path)
        require(audit['binding'] == binding, 'evaluation recovery audit identity')
        quarantine = home/audit['quarantine']
        require(quarantine.parent == home and quarantine.name.startswith('research_review.quarantine.'),
                'evaluation quarantine path')
        if audit['status'] == 'PREPARED':
            if not quarantine.exists():
                require(folder.is_dir() and audit['files'] == {
                    p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()},
                    'interrupted recovery source identity')
                folder.rename(quarantine)
            archive = home/'research_review.zip'
            if audit['archive_sha256'] is not None and archive.exists():
                require(sha(archive) == audit['archive_sha256'], 'interrupted archive identity')
                archive.rename(home/(quarantine.name+'.zip'))
            audit = dict(audit, status='QUARANTINED')
            write_json(path, audit)
        recoveries.append(audit)
    if folder.exists() and any(folder.iterdir()):
        token = uuid.uuid4().hex
        quarantine = home/('research_review.quarantine.'+token)
        audit_path = home/('EVALUATION_RECOVERY_'+token+'.json')
        archive = home/'research_review.zip'
        audit = dict(status='PREPARED', binding=binding,
                     reason='Incomplete evaluation restarted with identical ownership',
                     original=folder.name, quarantine=quarantine.name,
                     files={p.relative_to(folder).as_posix(): sha(p)
                            for p in folder.rglob('*') if p.is_file()},
                     archive_sha256=sha(archive) if archive.exists() else None)
        write_json(audit_path, audit)
        folder.rename(quarantine)
        if archive.exists():
            archive.rename(home/(quarantine.name+'.zip'))
        audit = dict(audit, status='QUARANTINED')
        write_json(audit_path, audit)
        recoveries.append(audit)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder/'EVALUATION_STARTED.json', identity)
    write_json(folder/'EVALUATION_RECOVERY.json', dict(restarts=recoveries))


def evaluate_and_archive(days, features, home, plan, receipts, a3home):
    home, a3home = Path(home), Path(a3home)
    fixture = plan.get('fixture') is True
    final_step = next(iter(receipts.values()))['step'] if fixture else 2000
    require(all(r['step'] == final_step for r in receipts.values()), 'uniform final step')
    _, _, calibration, score = calibrate(days)
    available = ca.domains(days, score, calibration['high_severity_threshold'])
    slices = {name: _guard(days, available[name]) for name in DOMAINS}
    expected = {(a, s) for a in (*ARMS, *REFERENCES, 'A3') for s in SEEDS}
    require(set(receipts) == {f'{a}-S{s}' for a in ARMS for s in SEEDS}, '14 P-Opt fit receipts')
    checkpoints = {key: sha(home/key/'checkpoint.pt') for key in receipts}
    for key, receipt in receipts.items():
        require(receipt == read(home/key/'COMPLETE.json') and
                receipt['checkpoint_sha256'] == checkpoints[key] and receipt['step'] == final_step, 'P fit completion identity: '+key)
    reference_home = Path(plan.get('fixture_P_home', plan.get('reference_p_home', plan.get('original_p_home', Path(__file__).resolve().parents[2]/'CHIFENG_H96_P_PROCESS_MODEL_FORMAL'))))
    reference_binding = _reference_identity(reference_home, fixture=fixture)
    if plan.get('fixture') is not True:
        from popt_assets import P_PLAN
        require(reference_binding['plan_sha256'] == P_PLAN, 'authoritative original P plan')
    a3_receipts = {}
    for seed in SEEDS:
        task = f'A3-S{seed}'
        if fixture and not (a3home/task/'COMPLETE.json').exists():
            a3_receipts[task] = dict(checkpoint_sha256=sha(a3home/task/'checkpoint.pt'))
            continue
        receipt = read(a3home/task/'COMPLETE.json')
        require(receipt['step'] == 2000 and receipt['checkpoint_sha256'] == sha(a3home/task/'checkpoint.pt'), 'A3 reference receipt')
        a3_receipts[task] = receipt
    anchors = {f'A3-S{s}': sha(a3home/f'A3-S{s}'/'checkpoint.pt') for s in SEEDS}
    anchor_exports = {} if plan.get('fixture') is True else {
        name: sha(a3home/'research_review'/(name+'_POINTWISE.csv')) for name in DOMAINS}
    used = np.unique(np.concatenate(list(slices.values())))
    inputs = {k: _array_sha(np.asarray(features[k])[used]) for k in FEATURES}
    for k in ('dates', 'x', 'power', 'night'):
        inputs['days.'+k] = _array_sha(getattr(days, k)[used])
    inputs['history'] = _array_sha(days.history(used))
    for k in ('yscale', 'ymean', 'span', 'ramp', 'pv_threshold'):
        inputs[k] = _array_sha(np.asarray(getattr(days, k)))
    inputs['slices'] = canonical({k: v.tolist() for k, v in slices.items()})
    binding = dict(A3_receipts=a3_receipts, teacher_cache=_teacher_identity(home), original_P=reference_binding, source=_source_identity(), snapshots=_snapshot_identity(home, fixture=fixture, receipts=receipts), plan=canonical(plan), fits=receipts, checkpoints=checkpoints,
                   anchors=anchors, anchor_exports=anchor_exports, inputs=inputs,
                   evaluator_sha256=sha(Path(__file__)))
    folder = home/'research_review'
    marker = folder/'COMPLETE.json'
    if marker.exists():
        rec = read(marker)
        changed = sorted(k for k in set(rec['binding']) | set(binding)
                         if rec['binding'].get(k) != binding.get(k))
        require(not changed, 'P completed evaluation binding identity: '+', '.join(changed))
        require(rec['files'] == {
            p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file() and p != marker},
            'P completed evaluation file identity')
    else:
        _prepare_incomplete_review(home, folder, binding)
        began = time.perf_counter()
        rows, audited, mechanism = [], [], []
        diagdir = folder/'mechanisms'
        diagdir.mkdir()
        for domain, ids in slices.items():
            predictions = {}
            if plan.get('fixture') is True:
                for seed in SEEDS:
                    raw = h96_fit.predict(days, a3home/f'A3-S{seed}'/'checkpoint.pt', True, h96_fit.CONFIG, ids)
                    predictions['A3', seed] = (raw, project(raw, days.night[ids]))
            else:
                predictions.update(d1_assets.historical_predictions(a3home, domain, days, ids, names={'A3': 'A3'}))
            from p_evaluate import predict as original_predict
            for reference in REFERENCES:
                for seed in SEEDS:
                    raw = original_predict(days, features, reference_home/f'{reference}-S{seed}'/'checkpoint.pt', reference, ids)
                    predictions[reference, seed] = (raw, project(raw, days.night[ids]))
            for arm in ARMS:
                for seed in SEEDS:
                    raw, evidence = _infer(days, features, home/f'{arm}-S{seed}'/'checkpoint.pt', arm, ids, True)
                    predictions[arm, seed] = (raw, project(raw, days.night[ids]))
                    evidence['frozen_A3_raw'] = predictions['A3', seed][0]
                    evidence['teacher_drift_raw'] = raw - predictions['A3', seed][0]
                    np.savez_compressed(diagdir/f'{domain}_{arm}-S{seed}.npz', **evidence)
                    mechanism.append(dict(domain=domain, method=arm, seed=seed,
                                          teacher_drift_mean_abs=float(np.abs(evidence['teacher_drift_raw']).mean()),
                                          process_delta_mean_abs=float(np.abs(evidence['process_prediction_delta']).mean()),
                                          process_delta_max_abs=float(np.abs(evidence['process_prediction_delta']).max()),
                                          diagnostic_keys=';'.join(k for k in evidence if k.startswith('diagnostic/'))))
            require(set(predictions) == expected, '22 model-seed predictions including frozen A3/P0/P3/P4')
            for raw, phys in predictions.values():
                require(raw.shape == phys.shape == (len(ids), 96, 3) and
                        np.isfinite(raw).all() and np.isfinite(phys).all(), 'finite prediction coverage')
            path = folder/(domain+'_POINTWISE.csv')
            csv_file(path, point_rows(days, domain, ids, predictions))
            domain_rows = list(metrics(days, domain, ids, predictions))
            rows.extend(domain_rows)
            audited.extend(recompute(path, domain_rows, days, ids, expected))
        f = pd.DataFrame(rows)
        f.to_csv(folder/'METRICS.csv', index=False)
        means = f.groupby(['domain', 'method', 'view', 'group', 'target'], dropna=False).mean(numeric_only=True).reset_index()
        means['seed'] = 'mean'
        means.to_csv(folder/'TWO_SEED_MEAN_METRICS.csv', index=False)
        paired(rows).to_csv(folder/'PAIRED.csv', index=False)
        csv_file(folder/'POINTWISE_RECOMPUTATION.csv', audited)
        csv_file(folder/'PROCESS_MECHANISM_SUMMARY.csv', mechanism)
        # Preserve the complete update trajectory and actual exposure in the
        # automatic review, without re-running any optimizer update.
        _export_training(home, folder, receipts, final_step)
        _export_snapshots(days, features, home, folder, slices, binding['snapshots'], fixture, final_step)
        write_json(folder/'FIT_RECEIPTS.json', receipts)
        write_json(folder/'RUN_IDENTITY.json', plan)
        write_json(folder/'MODEL_SHA256.json', dict(POpt=checkpoints, original_P=reference_binding, frozen_A3=anchors))
        source = Path(__file__).resolve().parents[1]
        configdir = folder/'configuration'
        configdir.mkdir()
        for p in sorted(source.iterdir()):
            if p.is_file() and p.suffix.lower() in ('.md', '.json', '.csv'):
                shutil.copyfile(p, configdir/p.name)
        shutil.copytree(source/'src', folder/'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        (folder/'START_HERE.md').write_text(
            'H96-P-Opt review. Final Test sealed. Formal results use appended step 2000 only. '
            'METRICS contains Raw/Phys, daily, 6h, every lead, PV effective daylight and ramp metrics in all four domains. '
            'PAIRED retains matched seed directions and two-seed means; negative deltas favor the first method. '
            'Frozen A3/P0/P3/P4 are references, never fitted here. Train domains are fitting diagnostics. '
            'SNAPSHOT_METRICS contains every available fixed snapshot with explicit appended step; no best checkpoint selection. '
            'POINTWISE_RECOMPUTATION independently audits all formal slices. Snapshot slices are audited separately. '
            'Mechanisms retain process-off predictions, frozen A3 drift and detached activations. '
            'TRAINING_MECHANISM preserves every trace field including module gradients, norms and relative updates. '
            'Recovery preserves interrupted bytes in quarantines using the original P recovery transaction.\n', encoding='utf8')
        require(_snapshot_identity(home, fixture=fixture, receipts=receipts) == binding['snapshots'],
                'snapshot trajectory changed during evaluation')
        files = sorted(p for p in folder.rglob('*') if p.is_file())
        (folder/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(folder).as_posix()}\n' for p in files), encoding='utf8')
        write_json(marker, dict(status='COMPLETE', binding=binding, evaluation_seconds=time.perf_counter()-began,
                               files={p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}))
    began = time.perf_counter()
    archive = home/'research_review.zip'
    if not archive.exists():
        tmp = archive.with_suffix('.tmp')
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file():
                    z.write(p, p.relative_to(folder).as_posix())
        os.replace(tmp, archive)
    with zipfile.ZipFile(archive) as z:
        files = {p.relative_to(folder).as_posix(): p for p in folder.rglob('*') if p.is_file()}
        require(z.testzip() is None and len(z.namelist()) == len(files) and set(z.namelist()) == set(files) and
                all(z.read(n) == p.read_bytes() for n, p in files.items()), 'P zip CRC/member byte identity')
    return dict(archive_sha256=sha(archive), evaluation_seconds=read(marker)['evaluation_seconds'],
                archive_seconds=time.perf_counter()-began)


# Compatibility for callers that previously invoked a report function.
report = evaluate_and_archive


def _source_identity(root=None):
    # Only the package's source tree is authoritative. In-package fixture runs
    # may contain archived src trees; discovering those makes completion mutate
    # its own input identity. Root configs/scripts remain bound as before.
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    candidates = list(root.iterdir()) + list((root/'src').rglob('*'))
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(candidates)
            if p.is_file() and p.name != 'POPT_SYNTHETIC_ACCEPTANCE.json'
            and p.suffix.lower() in ('.py', '.json', '.csv', '.md')}


def _reference_identity(home, fixture=False):
    if fixture:
        return dict(fixture=True, fits={f'{arm}-S{seed}': dict(checkpoint_sha256=sha(home/f'{arm}-S{seed}'/'checkpoint.pt'))
                    for arm in REFERENCES for seed in SEEDS})
    done = read(home/'COMPLETE.json')
    require(done['status'] == 'COMPLETE', 'original P completion')
    plan = read(home/'RUN_IDENTITY.json')
    require(done['plan_sha256'] == canonical(plan), 'original P plan identity')
    result = dict(plan_sha256=canonical(plan), completion_sha256=sha(home/'COMPLETE.json'), fits={})
    for arm in REFERENCES:
        for seed in SEEDS:
            task = f'{arm}-S{seed}'
            receipt = read(home/task/'COMPLETE.json')
            require(receipt == done['fits'][task] and receipt['step'] == 2000 and
                    receipt['checkpoint_sha256'] == sha(home/task/'checkpoint.pt'), 'original P reference identity: '+task)
            result['fits'][task] = receipt
    return result


def _snapshot_identity(home, fixture=False, receipts=None):
    """Require the full fixed trajectory and bind every snapshot to its fit owner.

    Accept the trainer's eval_snapshots layout and the earlier snapshots layout.
    Duplicate steps across layouts are ambiguous and rejected, never selected.
    """
    result = {}
    expected_steps = (0, 2, 3, 25, 50, 52) if fixture else SNAPSHOT_STEPS
    for arm in ARMS:
        for seed in SEEDS:
            task = f'{arm}-S{seed}'
            paths = sorted(p for name in ('eval_snapshots', 'snapshots')
                           for p in (home/task/name).glob('*.pt'))
            found = set()
            for path in paths:
                state = torch.load(path, map_location='cpu', weights_only=False)
                step = state['step']
                require(type(step) is int and step in expected_steps, 'fixed snapshot step: '+str(path))
                require(step not in found, 'duplicate snapshot step: '+task+':'+str(step))
                found.add(step)
                if receipts is not None:
                    receipt = receipts[task]
                    require(state.get('binding') == receipt['binding'] and
                            state.get('initial') == receipt['initial'], 'snapshot fit ownership: '+str(path))
                key = task+':'+str(step)
                result[key] = dict(path=path.relative_to(home).as_posix(), sha256=sha(path), step=step)
            require(found == set(expected_steps),
                    'incomplete snapshot coverage: '+task+' missing '+str(sorted(set(expected_steps)-found)))
    return result


def _export_snapshots(days, features, home, folder, slices, snapshots, fixture=False, final_step=2000):
    rows, audits = [], []
    out = folder/'snapshots'
    out.mkdir()
    for domain in ('Cold-Val', 'Ordinary Val'):
        ids = slices[domain]
        for key, item in snapshots.items():
            task = key.split(':')[0]
            arm, seed = task.split('-S'); seed = int(seed)
            path = home/item['path']
            require(sha(path) == item['sha256'], 'snapshot identity before inference')
            raw = predict(days, features, path, arm, ids)
            predictions = {(arm, seed): (raw, project(raw, days.night[ids]))}
            csvpath = out/f"{domain}_{task}_step{item['step']}_POINTWISE.csv"
            csv_file(csvpath, point_rows(days, domain, ids, predictions))
            values = list(metrics(days, domain, ids, predictions))
            checked = recompute(csvpath, values, days, ids, set(predictions))
            rows.extend(dict(step=item['step'], **row) for row in values)
            audits.extend(dict(step=item['step'], **row) for row in checked)
    pd.DataFrame(rows).to_csv(folder/'SNAPSHOT_METRICS.csv', index=False)
    pd.DataFrame(audits).to_csv(folder/'SNAPSHOT_RECOMPUTATION.csv', index=False)
    write_json(folder/'SNAPSHOT_COVERAGE.json', dict(fixture_snapshot_mapping={'0':0,'250':2,'500':3,'1000':25,'1500':50,'2000':52} if fixture else None, fixed_steps=(0, 2, 3, 25, 50, 52) if fixture else SNAPSHOT_STEPS, available=snapshots,
               checkpoint_selection=False, formal_step=final_step))


def _export_training(home, folder, receipts, final_step):
    rows, modules = [], []
    for task in receipts:
        state = torch.load(home/task/'checkpoint.pt', map_location='cpu', weights_only=False)
        require(state['step'] == final_step, 'formal checkpoint step')
        for row in state['trace']:
            # Preserve nested evidence losslessly as JSON cells as well as a long gradient view.
            rows.append(dict(task=task, **{k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                                          for k, v in row.items()}))
            for module, value in (row.get('gradients') or {}).items():
                modules.append(dict(task=task, step=row['step'], module=module, gradient_norm=value))
    pd.DataFrame(rows).to_csv(folder/'TRAINING_MECHANISM.csv', index=False)
    pd.DataFrame(modules).to_csv(folder/'PROCESS_GRADIENTS.csv', index=False)
    metadata = {}
    for p in sorted(home.rglob('*.json')):
        if 'teacher' in p.as_posix().lower() and 'research_review' not in p.as_posix():
            metadata[p.relative_to(home).as_posix()] = dict(sha256=sha(p), metadata=read(p))
    write_json(folder/'TEACHER_CACHE_METADATA.json', metadata)


def _teacher_identity(home):
    return {p.relative_to(home).as_posix(): sha(p) for p in sorted(home.rglob('*'))
            if p.is_file() and 'teacher' in p.relative_to(home).as_posix().lower()
            and 'research_review' not in p.relative_to(home).as_posix()
            and p.suffix.lower() in ('.json', '.npz', '.npy', '.pt')}
