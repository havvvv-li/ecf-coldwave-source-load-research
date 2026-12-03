import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from h96_data import TARGETS, project, read, require, sha
from h96_review import metrics, point_rows, csv_file
from popt_evaluate import _prepare_incomplete_review, recompute
from popt_train import state_hash
from runtime import canonical, write_json
from s_o4_assets import inputs
from h_model import ARMS, SEEDS, DualPath
from h_train import load_checkpoint

DOMAINS = ('Cold-Val', 'Ordinary Val', 'Train Cold', 'Train high noncold')
PAIRS=(('H1','O4'),('H1','S1'),('H1','S2'),('H2','H1'),('H3-Static','H1'),
       ('H3-Dynamic','H3-Static'),('H3-Dynamic','O4'),('H4','H1'),('H4','O4'))


def contrasts(frame):
    keys = ['domain','seed','view','group','target']
    differences = []
    for a,b in PAIRS:
        if b not in set(frame.method):
            continue
        joined = frame[frame.method==a].merge(frame[frame.method==b],on=keys,
                    suffixes=('_a','_b'),validate='one_to_one')
        block = joined[keys].copy()
        block['contrast'] = a+' - '+b
        for col in frame.columns.difference(keys+['method','n']):
            block[col+'_delta'] = joined[col+'_a']-joined[col+'_b']
        differences.append(block)
    result = pd.concat(differences,ignore_index=True)
    means = result.groupby(['domain','view','group','target','contrast']).mean(numeric_only=True).reset_index()
    means['seed'] = 'mean'
    return pd.concat([result,means],ignore_index=True)


def original_predictions(formal,domain,days,ids):
    name = domain+'_POINTWISE.csv'
    folder = formal/'research_review'
    require(sha(folder/name)==read(folder/'COMPLETE.json')['files'][name], 'reference pointwise identity')
    df = pd.read_csv(folder/name,float_precision='round_trip')
    result = {}
    for method in ('A3','O4','S1','S2','S3-Static','S3-Dynamic'):
        for seed in SEEDS:
            block = df[(df.method==method)&(df.seed==seed)]
            groups = [block[block.target==k].sort_values(['date','lead_minutes']) for k in TARGETS]
            for g in groups:
                require(np.array_equal(g.date.to_numpy(),np.repeat(days.dates[ids].astype(str),96))
                        and np.array_equal(g.lead_minutes.to_numpy(),np.tile(np.arange(1,97)*15,len(ids))), 'anchor point ordering')
            result[method,seed] = tuple(np.stack([g[v].to_numpy().reshape(len(ids),96) for g in groups],-1)
                                        for v in ('raw','phys'))
    return result


def predict(model,days,features,ids):
    evidence = {}
    with torch.no_grad():
        for start in range(0,len(ids),16):
            batch = inputs(days,features,ids[start:start+16])
            value,detail = model(*batch,diagnostic=True)
            require(torch.equal(detail['baseline'],model(*batch,off=True)), 'disable both H paths restores O4')
            detail['normalized'] = value
            for key,x in detail.items():
                require(torch.isfinite(x).all().item(),'finite evaluation '+key)
                evidence.setdefault(key,[]).append(x.numpy())
    return {k:np.concatenate(v) for k,v in evidence.items()}


def mechanisms(folder,domain,method,seed,days,features,ids,d):
    rows=[]
    states=features['state_hourly'][ids,-24:]
    masks=features['state_support_mask'][ids,-24:]>0
    gates=d['gates']
    s=d['shared_residual'].reshape(len(ids),24,4).mean(-1)
    p=d['private_residual'].reshape(len(ids),24,4,3).mean(2)
    def hourly_abs(a,b):
        return (np.abs(d[a]-d[b])*days.yscale).reshape(len(ids),24,4,3).mean(2)
    shared_effect=hourly_abs('normalized','private_only')
    private_effect=hourly_abs('normalized','shared_only')
    state_effect=hourly_abs('normalized','mean_state')
    ungated=hourly_abs('normalized','ungated')
    for j,day in enumerate(days.dates[ids]):
        for t in range(24):
            for k,target in enumerate(TARGETS):
                g_s,g_p=float(gates[j,t,k]),float(gates[j,t,k+3])
                rows.append(dict(domain=domain,method=method,seed=seed,date=str(day),hour=t,target=target,
                    shared_gate=g_s,private_gate=g_p,
                    shared_logit=float(d['gate_logits'][j,t,k]),private_logit=float(d['gate_logits'][j,t,k+3]),shared_saturated=abs(g_s-1)>=.45,
                    private_saturated=abs(g_p-1)>=.45,shared_hidden_abs=float(s[j,t]*g_s),
                    private_hidden_abs=float(p[j,t,k]*g_p),shared_power_delta_abs=float(shared_effect[j,t,k]),
                    private_power_delta_abs=float(private_effect[j,t,k]),state_sensitivity_abs=float(state_effect[j,t,k]),
                    modulation_delta_abs=float(ungated[j,t,k]),
                    **{name:float(states[j,t,q]) if masks[j,t,q] else None for q,name in enumerate(('T','C','R'))}))
    np.savez_compressed(folder/f'{domain}_{method}-S{seed}.npz',ids=ids,dates=days.dates[ids],
                        TCR=states,support=masks,truth=days.power[ids],night=days.night[ids],**d)
    return rows


def ablations(domain,arm,seed,days,ids,d):
    predictions={}
    for key in ('normalized','shared_only','private_only','baseline'):
        value=d[key]*days.yscale+days.ymean
        predictions[key,seed]=(value,project(value,days.night[ids]))
    rows=[]
    groups=[('all',np.ones(len(ids),bool))]+[(str(day),days.dates[ids]==day) for day in days.dates[ids]]
    for view in ('raw','phys'):
        for group,keep in groups:
            target=days.power[ids][keep]
            losses={k:np.abs(v[view=='phys'][keep]-target).mean(axis=(0,1)) for (k,_),v in predictions.items()}
            for k,metric in losses.items():
                for index,name in enumerate(TARGETS):
                    rows.append(dict(domain=domain,arm=arm,seed=seed,view=view,group=group,
                        mode=k,target=name,MAE=float(metric[index]),normalized_MAE=float(metric[index]/days.span[index]),
                        interaction_MAE=float((losses['normalized']-losses['shared_only']-losses['private_only']+
                            losses['baseline'])[index])))
                rows.append(dict(domain=domain,arm=arm,seed=seed,view=view,group=group,mode=k,target='joint',
                    MAE=None,normalized_MAE=float(np.mean(metric/days.span)),interaction_MAE=None))
    return rows


def archive_review(days, features, domains, anchors, home, plan, fits, formal):
    folder = home/'research_review'
    marker = folder/'COMPLETE.json'
    zip_path = home/'research_review.zip'
    binding = dict(plan=canonical(plan),fits=fits)
    started = time.perf_counter()
    if marker.exists():
        rec = read(marker)
        require(rec['binding']==binding and rec['files']==file_hashes(folder,marker),'completed evaluation identity')
    else:
        _prepare_incomplete_review(home,folder,binding)
        detail_dir = folder/'mechanisms'
        detail_dir.mkdir()
        records, audited, diagnostic_rows, ablation_rows = [], [], [], []
        for domain in DOMAINS:
            ids = np.sort(domains[domain])
            references = original_predictions(formal,domain,days,ids) if formal is not None else {}
            predictions = dict(references)
            for seed in SEEDS:
                for arm in ARMS:
                    task = f'{arm}-S{seed}'
                    path = home/task/'checkpoint.pt'
                    require(sha(path)==fits[task]['checkpoint_sha256'],'evaluation checkpoint')
                    state = load_checkpoint(path)
                    model = DualPath(arm,anchors[seed]['state'],seed).eval()
                    model.load_state_dict(state['model'],strict=True)
                    require(state_hash(model.o4.state_dict())==fits[task]['frozen'],'evaluation frozen O4')
                    d = predict(model,days,features,ids)
                    raw = d['normalized']*days.yscale+days.ymean
                    predictions[arm,seed] = raw,project(raw,days.night[ids])
                    baseline = d['baseline']*days.yscale+days.ymean
                    if formal is None:
                        predictions['O4',seed] = baseline,project(baseline,days.night[ids])
                        with torch.no_grad():
                            a3 = model.o4.base(*inputs(days,features,ids)[:2]).numpy()*days.yscale+days.ymean
                        predictions['A3',seed] = a3,project(a3,days.night[ids])
                    else:
                        require(np.allclose(baseline,references['O4',seed][0],rtol=0,atol=1e-8),'restored O4 versus official predictions')
                    ablation_rows.extend(ablations(domain,arm,seed,days,ids,d))
                    diagnostic_rows.extend(mechanisms(detail_dir,domain,arm,seed,days,features,ids,d))
            path = folder/(domain+'_POINTWISE.csv')
            csv_file(path,point_rows(days,domain,ids,predictions))
            rows = list(metrics(days,domain,ids,predictions))
            records.extend(rows)
            audited.extend(recompute(path,rows,days,ids,set(predictions)))
        frame = pd.DataFrame(records)
        frame.to_csv(folder/'METRICS.csv',index=False)
        frame.groupby(['domain','method','view','group','target']).mean(numeric_only=True).drop(columns='seed').reset_index().to_csv(folder/'TWO_SEED_MEANS.csv',index=False)
        contrasts(frame).to_csv(folder/'PAIRED.csv',index=False)
        csv_file(folder/'INDEPENDENT_RECOMPUTATION.csv',audited)
        hourly = pd.DataFrame(diagnostic_rows)
        hourly.to_csv(folder/'HOURLY_MECHANISMS.csv',index=False)
        grouping = ['domain','method','seed','target']
        columns=['shared_gate','private_gate','shared_hidden_abs','private_hidden_abs',
                 'shared_power_delta_abs','private_power_delta_abs','state_sensitivity_abs','modulation_delta_abs']
        hourly.groupby(grouping)[columns].agg(['mean','std','min','max']).to_csv(folder/'MECHANISM_DISTRIBUTIONS.csv')
        hourly.groupby(grouping)[['shared_saturated','private_saturated']].mean().to_csv(folder/'GATE_SATURATION.csv')
        hourly.groupby(grouping+['date'])[['shared_gate','private_gate']].std().to_csv(folder/'GATE_HOURLY_VARIATION.csv')
        conditioned=[]
        for name in ('T','C','R'):
            data=hourly.dropna(subset=[name]).copy()
            data['state_bin']=np.select([data[name]<1/3,data[name]<2/3],['[0,1/3)','[1/3,2/3)'],default='[2/3,1]')
            result=data.groupby(grouping+['state_bin'])[columns].agg(['mean','size'])
            result.columns=['_'.join(c) for c in result.columns]
            conditioned.append(result.reset_index().assign(state=name))
        pd.concat(conditioned).to_csv(folder/'STATE_CONDITIONED.csv',index=False)
        pd.DataFrame(ablation_rows).to_csv(folder/'PATH_ABLATIONS.csv',index=False)
        for task in fits:
            state = load_checkpoint(home/task/'checkpoint.pt')
            write_json(folder/(task+'_TRAINING_TRACE.json'),state['trace'])
        write_json(folder/'FIT_RECEIPTS.json',fits)
        write_json(folder/'RUN_IDENTITY.json',plan)
        (folder/'START_HERE.md').write_text(
            ('SYNTHETIC ACCEPTANCE ONLY. ' if plan['config'].get('fixture') else 'Formal step 2000. ') +
            'Cold-Val joint Phys normalized MAE is primary. Compare each seed before means. '
            'PAIRED is candidate minus reference. Ablations are within-checkpoint interventions. Oracle weather and zero-delay history apply. Train results are diagnostics. Three cold days and two seeds support directional evidence. Final Test sealed.\n',encoding='utf-8')
        files = file_hashes(folder,marker)
        (folder/'SHA256SUMS.txt').write_text(''.join(f'{h}  {n}\n' for n,h in files.items()),encoding='utf-8')
        write_json(marker,dict(binding=binding,files=file_hashes(folder,marker),
                               evaluation_seconds=time.perf_counter()-started))
    began = time.perf_counter()
    if not zip_path.exists():
        temporary = zip_path.with_suffix('.tmp')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
            for name in file_hashes(folder):
                archive.write(folder/name,name)
        os.replace(temporary,zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        files = file_hashes(folder)
        require(archive.testzip() is None and len(archive.namelist())==len(files)
                and set(archive.namelist())==set(files)
                and all(archive.read(n)==(folder/n).read_bytes() for n in files),'review ZIP identity')
    return dict(sha256=sha(zip_path),evaluation_seconds=read(marker)['evaluation_seconds'],
                archive_seconds=time.perf_counter()-began)


def file_hashes(folder,exclude=None):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p!=exclude}

