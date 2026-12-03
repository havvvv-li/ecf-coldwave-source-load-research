from pathlib import Path
import sys,json
import numpy as np,pandas as pd
repo=Path(sys.argv[1]).resolve();bundle=repo/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1'
parts=pd.read_csv(bundle/'POINTWISE_PARTITIONS.csv')
source=pd.read_csv(bundle/'SOURCE_ASSET_MANIFEST.csv').set_index('source_asset_id')
rows=[]
for (experiment,domain),items in parts.groupby(['experiment','domain']):
    data=pd.concat([pd.read_csv(bundle/p,float_precision='round_trip') for p in items.path],ignore_index=True)
    ids=set(data.source_asset_id);assert len(ids)==1
    sid=next(iter(ids));r=source.loc[sid]
    original=pd.read_csv(repo/r.archive_path,float_precision='round_trip',usecols=['method','seed','target','target_time','date','lead_minutes','truth','raw','phys'])
    original=original[original.method.isin(data.method.unique())].rename(columns={'target_time':'timestamp','lead_minutes':'lead','truth':'y_true','raw':'y_pred_raw','phys':'y_pred_phys'})
    keys=['method','seed','target','timestamp']
    data=data.sort_values(keys).reset_index(drop=True);original=original.sort_values(keys).reset_index(drop=True)
    assert len(data)==len(original)
    for col in keys+['date','lead','y_true','y_pred_raw','y_pred_phys']:
        np.testing.assert_array_equal(data[col],original[col],err_msg=str((experiment,domain,col)))
    rows.append(dict(experiment=experiment,domain=domain,rows=len(data),source_asset_id=sid,source_sha256=r.sha256,numeric_and_time_equality='EXACT'))
result=dict(status='PASS',total_rows=sum(x['rows'] for x in rows),groups=rows)
Path(__file__).with_name('EXACT_SOURCE_VALUE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print('Exact values and original timestamps verified',result['total_rows'])
