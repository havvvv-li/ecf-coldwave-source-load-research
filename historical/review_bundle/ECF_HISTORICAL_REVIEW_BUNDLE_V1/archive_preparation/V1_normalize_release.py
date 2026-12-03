from pathlib import Path
import hashlib,csv
h=Path(__file__).resolve().parents[2]/'historical'
for p in sorted(h.glob('ECF_*')):
    s=p.read_text(encoding='utf8')
    if p.name=='ECF_HISTORICAL_SHA256_MANIFEST.csv':
        s='\n'.join(x for x in s.splitlines() if not x.startswith('UNRESOLVED-'))+'\n'
    p.write_bytes(s.encode())
with (h/'RELEASE_ALLOWLIST.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['path','sha256','bytes','handling'])
    for p in sorted(h.glob('ECF_*')):
        writer.writerow(['historical/'+p.name,hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_size,'sanitized metadata and aggregate only'])
