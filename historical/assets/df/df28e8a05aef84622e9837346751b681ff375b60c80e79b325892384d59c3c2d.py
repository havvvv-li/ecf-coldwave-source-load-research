import csv
import hashlib
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
files = sorted(p for p in root.iterdir() if p.is_file() and p.name not in
               {"patch_local.py","finalize_edits.py","PACKAGE_SHA256.csv"} and p.suffix!=".zip")
for f in files:
    if f.suffix==".py":
        compile(f.read_bytes(),str(f),"exec")
index = root/"PACKAGE_SHA256.csv"
hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
with index.open("w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(("path","bytes","sha256"))
    w.writerows((p.name,p.stat().st_size,hashes[p.name]) for p in files)
hashes[index.name] = hashlib.sha256(index.read_bytes()).hexdigest()
archive = root.parent/"WCSL_M0_RESUMABLE_READY_20261110_FINAL.zip"
with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
    for name in hashes:
        z.write(root/name,arcname=root.name+"/"+name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(hashes)
    for name,expected in hashes.items():
        assert hashlib.sha256(z.read(root.name+"/"+name)).hexdigest()==expected
print(json.dumps({"path":str(archive),"files":len(hashes),"bytes":archive.stat().st_size,
                  "sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"crc":"PASS","member_sha256":"PASS"}))

