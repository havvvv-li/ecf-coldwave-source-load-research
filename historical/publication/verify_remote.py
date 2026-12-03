from pathlib import Path
import sys,json,hashlib,subprocess
import pandas as pd
LOCAL=Path(__file__).resolve().parents[2]
REMOTE=Path(sys.argv[1]).resolve()
WORK=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
expected='3fd2ea611b8fe0168c04ec3455b4df546a4d29d6'
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REMOTE,text=True).strip()
assert commit==expected,(commit,expected)
name='historical/ECF_HISTORICAL_RELEASE_MANIFEST.csv'
assert sha(LOCAL/name)==sha(REMOTE/name)
data=pd.read_csv(REMOTE/name)
paths=set(data.path)|{name}
disk={p.relative_to(REMOTE).as_posix() for p in (REMOTE/'historical').rglob('*') if p.is_file()}
assert paths==disk,(paths-disk,disk-paths)
for row in data.itertuples():
    p=REMOTE/row.path
    assert p.stat().st_size==row.bytes and sha(p)==row.sha256,p
    with p.open('rb') as f:assert not f.read(128).startswith(b'version https://git-lfs.github.com/spec/v1')
script=REMOTE/'historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/recompute.py'
subprocess.run([sys.executable,'-B',str(script),'--output',str(WORK/'remote_independent_recompute'),'--verify-assets'],check=True)
result=dict(status='REMOTE_ARCHIVE_VERIFIED',repository='havvvv-li/ecf-coldwave-source-load-research',branch='research/chifeng-esdf-active',
    input_remote_head='b184eee86c7b21fe08b56f0a1fa6dd48a95f42d5',input_local_head='042587a521a8b9f1b6ee1a337b982bba27dcf339',payload_commit=commit,
    local_historical_files=len(paths),remote_historical_files=len(disk),payload_manifest_rows=len(data),
    remote_historical_bytes=sum((REMOTE/p).stat().st_size for p in disk),sha256_verified_files=len(paths),
    git_lfs_used=False,git_lfs_pointer_files=0,manifest_sha256=sha(REMOTE/name),fit_calls=0,forward_calls=0,generation_calls=0,final_test_accesses=0)
(WORK/'REMOTE_PAYLOAD_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result,indent=2))
