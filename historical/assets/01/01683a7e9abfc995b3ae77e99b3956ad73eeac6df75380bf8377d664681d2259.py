from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cold_weights import calibrate, date_plan
from frozen_allocation import compare_csv, compare_json
from h96_data import load, read, require, sha, project
from h96_fit import digest
from p_process_features import build_features
from popt_assets import validate
from popt_evaluate import _features, _guard
from popt_models import build_model
from popt_train import state_hash
from runtime import canonical
from s_o4_model import ARMS, SEEDS, SO4

P_PLAN = 'b6f6738329a9e358186674bafb75a2a9e38fc2cb6b855420aee92cd1194df6bd'
P_ZIP = '96483e924a55c6a15c6a65191b4942769a79bdc0f0d4ff46fdf3e47c9c839330'
OPTIONS = ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad', 'foreach',
           'maximize', 'capturable', 'differentiable', 'fused')


def adam_options(state):
    group, = state['optimizer']['param_groups']
    return {k: group[k] for k in OPTIONS if k in group}


def inputs(days, features, ids):
    return torch.as_tensor(days.x[ids]), torch.as_tensor(days.history(ids)), _features(features, ids)


def real_assets(root):
    base = root.parent
    prod = base/'CHIFENG_H96_POPT_PRODUCTION_READY'
    formal = base/'CHIFENG_H96_POPT_FORMAL'
    review = formal/'research_review'
    z = base/'CHIFENG_H96_POPT_CHATGPT_REVIEW.zip'
    require(sha(z) == P_ZIP, 'P-Opt official review ZIP identity')
    plan = read(formal/'RUN_IDENTITY.json')
    approval = read(prod/'POPT_APPROVED.json')
    pending = read(prod/'POPT_APPROVAL_PENDING.json')
    require(canonical(plan) == P_PLAN == pending['plan_sha256'] and plan == pending['plan'], 'frozen P-Opt plan')
    require(bool(approval['researcher'].strip()) and approval == dict(
        pending, status='RESEARCHER_APPROVED_H96_POPT',
        researcher=approval['researcher'], approved_plan_sha256=P_PLAN), 'formal P-Opt approval')
    for name, expected in plan['sources'].items():
        require(sha(prod/name) == expected, 'P-Opt frozen source '+name)
    done = read(formal/'COMPLETE.json')
    evaluated = read(review/'COMPLETE.json')
    receipts = read(review/'FIT_RECEIPTS.json')
    require(done['status'] == 'COMPLETE' and done['plan_sha256'] == P_PLAN
            and receipts == done['fits'] and len(receipts) == 14, 'P-Opt completion chain')
    require(sha(formal/'research_review.zip') == done['review']['archive_sha256'], 'P-Opt original archive')
    days, data = load(root)
    frozen = read(root/'P_TRAIN_ONLY_TRANSFORMS.json')
    require(sha(root/'P_TRAIN_ONLY_TRANSFORMS.json')==sha(prod/'P_TRAIN_ONLY_TRANSFORMS.json'),
            'original P4 transform file identity')
    features,transforms = build_features(days,frozen=frozen)
    require(canonical(transforms)==canonical(frozen),'Train-only P4 transformations')
    old, a3home, _, _, _, _ = validate(prod, days, data, features)
    weights, table, meta, severity = calibrate(days)
    compare_csv(root/'C_R_TRAIN_SEVERITY.csv', table)
    compare_json(meta, read(root/'TRAIN_ONLY_WEIGHT_CALIBRATION.json'))
    import ca
    domains = ca.domains(days, severity, meta['high_severity_threshold'])
    domains = {k: _guard(days, v) for k, v in
               dict(domains, **{'Train legal': days.history_train}).items()}
    targets = ('wind', 'pv', 'load')
    tables = {}
    for domain in ('Ordinary Val', 'Cold-Val'):
        name = domain+'_POINTWISE.csv'
        require(sha(review/name) == evaluated['files'][name], 'frozen point forecasts '+domain)
        tables[domain] = pd.read_csv(review/name, float_precision='round_trip')
    anchors, samplers, register, replay = {}, {}, {}, []
    for seed in SEEDS:
        task = f'O4-S{seed}'
        cp = formal/task/'checkpoint.pt'
        receipt = receipts[task]
        require(read(cp.parent/'COMPLETE.json') == receipt and sha(cp) == receipt['checkpoint_sha256']
                and receipt['step'] == 2000 and receipt['cumulative_step'] == 4000, 'O4 final receipt '+task)
        state = torch.load(cp, map_location='cpu', weights_only=False)
        a3 = old['P_A3_initialization'][str(seed)]
        group = adam_options(state)
        require(group['lr'] == .001, 'O4 Adam LR')
        require(state['binding'] == receipt['binding'] and state['initial'] == receipt['initial']
                and state['step'] == 2000 and state['cumulative_step'] == 4000
                and state['binding']['arm'] == 'O4' and state['binding']['seed'] == seed
                and state['binding']['plan'] == P_PLAN and state['binding']['anchor_sha256'] == a3['sha256']
                and state['binding']['weights'] == a3['weights_sha256']
                and len(state['trace']) == 2000 and state_hash(state['model']) == receipt['model_sha256'],
                'O4 state / A3 binding '+task)
        from popt_train import initialize
        initial, _ = initialize('O4', seed, Path(a3['path']))
        require(state_hash(initial.state_dict()) == receipt['initial'], 'O4 exact A3/P4 initialization')
        require(state_hash(initial.base.state_dict()) == state_hash(
            {k[5:]: v for k, v in state['model'].items() if k.startswith('base.')}), 'O4 A3 backbone stayed frozen')
        schedule = date_plan(days, 'A3', seed, 6000)
        require(digest(schedule[:2000]) == a3['original_sampler_sha256']
                and digest(schedule[2000:4000]) == receipt['sampler']
                and digest(schedule[:4000]) == state['binding']['full_sampler']
                and all(row['sampler'] == digest(ids) for row, ids in zip(state['trace'], schedule[2000:4000])),
                'actual A3/O4 sampler prefix '+task)
        samplers[seed] = schedule[4000:]
        require(samplers[seed].shape == (2000, 40)
                and np.isin(samplers[seed],days.history_train).all(), 'S legal continuation')
        model = build_model('O4').eval()
        model.load_state_dict(state['model'], strict=True)
        variants = {arm: SO4(arm, state['model'], seed).eval() for arm in ARMS}
        for domain, ids in domains.items():
            maxdiff = 0.
            ref = []
            with torch.no_grad():
                for start in range(0, len(ids), 16):
                    batch = inputs(days, features, ids[start:start+16])
                    pred = model(*batch)
                    ref.append(pred.numpy())
                    for variant in variants.values():
                        require(torch.equal(pred, variant(*batch)) and torch.equal(pred, variant(*batch, off=True)),
                                'step0 bitwise equality '+domain)
            if domain in tables:
                raw = np.concatenate(ref) * days.yscale + days.ymean
                for view, values in [('raw',raw), ('phys',project(raw,days.night[ids]))]:
                    frame = tables[domain]
                    for k,target in enumerate(targets):
                        rows = frame[(frame.method=='O4') & (frame.seed==seed) & (frame.target==target)]
                        require(len(rows)==len(ids)*96, 'O4 official point count')
                        expected = rows[view].to_numpy()
                        diff = np.max(np.abs(values[...,k].ravel()-expected))
                        maxdiff = max(maxdiff,float(diff))
                        require(diff <= 1e-8, 'official O4 replay '+domain+' '+view)
            replay.append(dict(seed=seed, domain=domain, dates=len(ids), all_four_step0_max_abs=0., official_replay_max_abs=maxdiff if domain in tables else None))
        anchors[seed] = dict(state=state['model'], adam=group)
        register[str(seed)] = dict(checkpoint=str(cp), sha256=sha(cp), receipt_sha256=sha(cp.parent/'COMPLETE.json'),
                                   model_hash=receipt['model_sha256'], original_A3=a3, adam=group,
                                   A3_O4_sampler_sha256=digest(schedule[:4000]),
                                   S_sampler_sha256=digest(samplers[seed]))
    assets = dict(data=data, anchors=register, P_Opt_plan=P_PLAN, P_Opt_approval_sha256=sha(prod/'POPT_APPROVED.json'),
                  P_Opt_review_zip=P_ZIP, P_Opt_completion_sha256=sha(formal/'COMPLETE.json'),
                  pointwise={f'{k}_POINTWISE.csv': evaluated['files'][f'{k}_POINTWISE.csv'] for k in tables},
                  transforms_sha256=canonical(transforms), final_test='SEALED')
    return days, features, weights['A3'], domains, anchors, samplers, assets, replay, formal


