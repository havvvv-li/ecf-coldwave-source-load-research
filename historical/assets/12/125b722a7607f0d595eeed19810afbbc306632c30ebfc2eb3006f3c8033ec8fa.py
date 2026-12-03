from pathlib import Path
import hashlib,json,zipfile,xml.etree.ElementTree as ET
from PIL import Image
import pandas as pd
import numpy as np
O=Path(__file__).resolve().parents[2]; R=O/'07_REPRODUCIBILITY'
def sha(b):return hashlib.sha256(b).hexdigest()
source=json.loads((R/'source_manifest.json').read_bytes())
for s in source:
    p=Path(s['path'])
    assert p.stat().st_size==s['bytes'] and sha(p.read_bytes())==s['sha256'],p
figure_inputs={
'03_GENERATION_QUALITY':dict(marginal_ecdf='generation_input.npz',quantile='generation_input.npz',acf='generation_acf.csv',ramp_ecdf='generation_input.npz',diversity='generation_diversity_metrics.csv',weather_response='generation_condition_bins.csv',peak_range_duration='generation_daily_metrics.csv',joint_correlation='generation_joint_metrics.csv'),
'04_P1_FORECAST_DIAGNOSTIC':dict(forecast='P1_residuals.csv',residual='P1_residuals.csv',period_mae='P1_period_metrics.csv',peak_ramp='P1_daily_metrics.csv'),
'05_P2_H96_DIAGNOSTIC':dict(forecast='P2_residuals.csv',residual='P2_residuals.csv',ramp_response='P2_residuals.csv',daily_mae='P2_daily_metrics.csv',amplitude='P2_daily_metrics.csv',seed_stability='P2_daily_metrics.csv')}
figs=[]
for d,items in figure_inputs.items():
    for f,inputfile in items.items():
        q=next((O/d).glob('*diagnostic_figures'))
        png=q/(f+'.png');svg=q/(f+'.svg');table=O/d/inputfile
        with Image.open(png) as im:im.verify()
        ET.parse(svg)
        figs.append(dict(figure=png.relative_to(O).as_posix(),vector=svg.relative_to(O).as_posix(),data=table.relative_to(O).as_posix(),input_sha256=sha(table.read_bytes())))
pd.DataFrame(figs).to_csv(R/'figure_manifest.csv',index=False,encoding='utf-8-sig')
for tag,count in [('P1',3456),('P2',5184)]:
    d=next(O.glob('*_'+tag+'_*'))
    q=pd.read_csv(d/(tag+'_residuals.csv'));f=pd.read_csv(d/(tag+'_daily_metrics.csv'))
    assert len(q)==count and len(f)==count//64 and set(q.seed)=={42,3407}
    assert set(q.date)=={'2022-11-28','2022-11-29','2022-11-30'}
    keys=['method','seed','date','target']
    assert q.groupby(keys).size().eq(96).all()
    for k,a in q.groupby(keys):
        b=f.loc[np.logical_and.reduce([f[col].astype(str)==str(v) for col,v in zip(keys,k)])].iloc[0]
        np.testing.assert_allclose([b.MAE,b.ramp_MAE,b.energy_error_native_unit_h],
            [np.abs(a.phys-a.truth).mean(),np.abs(np.diff(a.phys)-np.diff(a.truth)).mean(),(a.phys-a.truth).sum()*.25],rtol=0,atol=1e-8)
    assert f.query("seed=='mean_42_3407'").shape[0]==count//192
with np.load(O/'03_GENERATION_QUALITY/generation_input.npz') as x:
    assert x['dates'].max()<np.datetime64('2022-09-21') and x['raw'].shape==(9,4,96,3)
with np.load(O/'05_P2_H96_DIAGNOSTIC/development_conditions.npz') as x:
    assert x['target_time'].max()<np.datetime64('2022-12-01') and x['prior_day_power'].shape==(3,96,3)
assert len(pd.read_csv(O/'06_CROSS_ANALYSIS/generation_forecast_relationships.csv'))==32
report=dict(source_files_reverified=len(source),figures_verified=len(figs),p1_points=3456,p2_points=5184,generated_trajectories=36,
            final_test_accessed=False,training_or_generation_started=False,status='PASS')
(R/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
sums=R/'SHA256SUMS.txt'
files={p.relative_to(O).as_posix():sha(p.read_bytes()) for p in sorted(O.rglob('*')) if p.is_file() and p!=sums and '__pycache__' not in p.parts}
sums.write_text(''.join(f'{h}  {name}\n' for name,h in files.items()),encoding='utf8')
out=O.with_suffix('.zip')
prefix=O.name+'/'
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for name in [*files,sums.relative_to(O).as_posix()]: z.write(O/name,prefix+name)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None and len(z.namelist())==len(files)+1
    for name,h in files.items(): assert sha(z.read(prefix+name))==h
    assert z.read(prefix+sums.relative_to(O).as_posix())==sums.read_bytes()
report.update(zip_crc='PASS',file_hashes_verified=len(files),zip_bytes=out.stat().st_size,zip_sha256=sha(out.read_bytes()))
with out.with_suffix('.zip.verification.json').open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
