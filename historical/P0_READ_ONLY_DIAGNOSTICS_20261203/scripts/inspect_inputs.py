from pathlib import Path
import pandas as pd,numpy as np,gzip,json,hashlib
REPO=Path(__file__).resolve().parents[3]
B=REPO/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
m=pd.read_csv(B/'SOURCE_ASSET_MANIFEST.csv').set_index('source_asset_id')
for sid in ['S00006','S00160','S00065','S00061','S00062','S00063','S00391','S00005','S00025','S00256','S00041','S00248']:
    row=m.loc[sid];p=REPO/row.archive_path
    print('\nASSET',sid,row.original_locator)
    if p.suffix in ('.csv','.gz'):
        x=pd.read_csv(p,nrows=3);print(x.to_string(index=False))
    else:
        text=p.read_text(encoding='utf8')
        if p.suffix=='.py':
            lines=text.splitlines()
            for i,l in enumerate(lines):
                if any(v in l for v in ['lead','shared','private','Baseline','baseline','state','gate','regime']):
                    if sid in ['S00025','S00256'] and i>75:continue
                    print(i+1,l)
        else:print(text[:4500])
with np.load(REPO/m.loc['S00014'].archive_path,allow_pickle=False) as z:
    print('PHYS',[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    print('time bounds',z['time'].min(),z['time'].max())
