from pathlib import Path
import numpy as np
from h96_data import require,read,sha
from p_assets import validate as validate_a3
from runtime import canonical
from p_evaluate import predict

P_PLAN='2feca05b85ec08a833a308b36c57e152df81f32119a081ab9599e75a5d915504'
def validate(root,days,ids,features):
    assets,a3home,register,replay=validate_a3(root,days,ids)
    production=root.parent/'CHIFENG_H96_P_PROCESS_MODEL_PRODUCTION_READY'
    home=root.parent/'CHIFENG_H96_P_PROCESS_MODEL_FORMAL'
    plan=read(home/'RUN_IDENTITY.json');done=read(home/'COMPLETE.json')
    require(canonical(plan)==done['plan_sha256']==P_PLAN and done['status']=='COMPLETE','original P completed plan')
    require(len(done['fits'])==14,'original P14 fits')
    for n,h in plan['sources'].items():require(sha(production/n)==h,'original P source '+n)
    for file in ('p_models.py','p_process_features.py','p_state_evolution.py','h96_fit.py','runtime.py'):
        require(sha(root/'src'/file)==sha(production/'src'/file),'frozen P structure '+file)
    for name,r in done['fits'].items():
        require(r==read(home/name/'COMPLETE.json') and sha(home/name/'checkpoint.pt')==r['checkpoint_sha256'] and r['step']==2000,'original P fit '+name)
    review=read(home/'research_review/COMPLETE.json')
    require(sha(home/'research_review.zip')==done['review']['archive_sha256'] and
            all(sha(home/'research_review'/n)==h for n,h in review['files'].items()),'original P review')
    # Reference predictions, not new fitting. Verify actual P0/P3/P4 replay.
    import pandas as pd
    checks=[]
    for domain in ('Cold-Val','Ordinary Val'):
        rows=pd.read_csv(home/'research_review'/(domain+'_POINTWISE.csv'),float_precision='round_trip')
        indices=days.domains[domain]
        for arm in ('P0','P3','P4'):
            for seed in (42,3407):
                value=predict(days,features,home/f'{arm}-S{seed}/checkpoint.pt',arm,indices)
                for j,target in enumerate(('wind','pv','load')):
                    part=rows[(rows.method==arm)&(rows.seed==seed)&(rows.target==target)]
                    require(np.allclose(value[...,j].ravel(),part.raw.to_numpy(),rtol=0,atol=1e-8),'P reference replay')
                checks.append(dict(domain=domain,arm=arm,seed=seed,status='PASS'))
    assets.update(original_P_plan=P_PLAN,original_P_complete=done,original_P_review=review)
    return assets,a3home,home,register,replay,checks
