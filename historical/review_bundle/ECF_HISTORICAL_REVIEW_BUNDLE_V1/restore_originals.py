"""Restore byte-identical original assets from deduplicated archive objects."""
from pathlib import Path
import argparse,gzip,shutil,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[2]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--group')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);base=a.output.resolve()
table=pd.read_csv(ROOT/'SOURCE_ASSET_MANIFEST.csv').fillna('')
if a.group:table=table[table.experiment_groups.str.split('|').map(lambda g:a.group in g)]
for row in table.itertuples():
    relative=Path(row.original_locator)
    assert not relative.is_absolute() and '..' not in relative.parts
    out=(base/relative).resolve();assert out.is_relative_to(base)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        assert hashlib.sha256(out.read_bytes()).hexdigest()==row.sha256
        continue
    src=REPO/row.archive_path;opener=gzip.open if row.encoding=='gzip' else open
    with opener(src,'rb') as f,out.open('xb') as dest:shutil.copyfileobj(f,dest)
    assert hashlib.sha256(out.read_bytes()).hexdigest()==row.sha256
print('Restored',len(table),'byte-identical original assets')
