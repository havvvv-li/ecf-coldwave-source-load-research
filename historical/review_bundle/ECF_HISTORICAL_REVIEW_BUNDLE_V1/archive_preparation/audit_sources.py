from pathlib import Path
import json,hashlib
import pandas as pd
REPO=Path(__file__).resolve().parents[2];R=REPO/'runs'
H=REPO/'historical';B=H/'review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
m=pd.read_csv(B/'SOURCE_ASSET_MANIFEST.csv').fillna('')
rows=[]
groups=[
('A3','CHIFENG_H96_COLD_AWARE_TRAINING_R2_FORMAL','CHIFENG_H96_COLD_AWARE_TRAINING_PRODUCTION_READY_R2'),
('O4','CHIFENG_H96_POPT_FORMAL','CHIFENG_H96_POPT_PRODUCTION_READY'),
('H2_H3','CHIFENG_H96_H_DUALPATH_FORMAL_R1','CHIFENG_H96_H_DUALPATH_PRODUCTION_READY_R1'),
('AUG','CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_FORMAL_V2','CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_PRODUCTION_READY_V2')]
for group,formal,production in groups:
    doc=json.loads((R/formal/'RUN_IDENTITY.json').read_bytes());plan=doc.get('plan',doc)
    for name,expected in plan['sources'].items():
        p=R/production/name
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest==expected,(group,name,digest,expected)
        orig=p.relative_to(REPO).as_posix()
        row=m[m.original_locator.eq(orig)]
        assert len(row)==1 and row.iloc[0].sha256==expected,(group,name,'not archived')
        rows.append(dict(experiment=group,original_locator=orig,source_asset_id=row.iloc[0].source_asset_id,sha256=expected,status='PASS'))
pd.DataFrame(rows).to_csv(B/'FROZEN_SOURCE_VERIFICATION.csv',index=False)
c=pd.read_csv(B/'CHECKPOINT_AND_CONFIG_INDEX.csv')
mapping={}
for group,formal,prod in groups:
    p='runs/'+formal+'/RUN_IDENTITY.json'
    mapping[group]=m[m.original_locator.eq(p)].source_asset_id.iloc[0]
c['configuration_source_asset_id']=c.experiment.map(mapping)
c.to_csv(B/'CHECKPOINT_AND_CONFIG_INDEX.csv',index=False)
# Explicit H2 and H3 navigation indexes reuse the shared source payloads.
for group in ['H2','H3']:
    folder=H/'experiments'/group;folder.mkdir(exist_ok=True)
    subset=m[m.experiment_groups.str.contains('H2_H3',regex=False)]
    subset.to_csv(folder/'ASSET_INDEX.csv',index=False)
    (folder/'README.md').write_text('# '+group+'\n\n来源与配置共用 H2_H3 审阅体系。索引指向已去重原件；逐点表 method 字段分别选 H2 或 H3-Static/H3-Dynamic，与同 seed O4/H1 配对。\n',encoding='utf8')
print('frozen production sources verified',len(rows))
