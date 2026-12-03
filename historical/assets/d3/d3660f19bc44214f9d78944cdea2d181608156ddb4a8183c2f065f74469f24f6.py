import csv
import importlib.util
import io
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

import ca
from acceptance import fixture,equal
from cold_weights import ARMS,SEEDS,calibrate,date_plan
from frozen_allocation import compare_csv,compare_json,RTOL,ATOL
from h96_data import require,sha,read
from runtime import write_json

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/"CHIFENG_H96_COLD_AWARE_TRAINING_PRODUCTION_READY_R1"

def reject(fn):
    try:
        fn()
    except (ValueError,csv.Error):
        return
    raise AssertionError("invalid frozen content accepted")

def write_variant(path,rows,newline):
    with path.open("w",encoding="utf8",newline="") as f:
        csv.writer(f,lineterminator=newline).writerows(rows)

def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    old_source=OLD/"src/ca.py"
    old_plan=read(OLD/"CA_APPROVAL_PENDING.json")
    require(sha(old_source)==old_plan["plan"]["sources"]["src/ca.py"],"original R1 source")
    for filename in ("h96_fit.py","cold_weights.py","h96_data.py","runtime.py"):
        require(sha(ROOT/"src"/filename)==sha(OLD/"src"/filename),"unchanged training dependency")
    spec=importlib.util.spec_from_file_location("frozen_R1_ca",old_source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    days=fixture()
    weights,table,calibration,score=calibrate(days)
    rows=[list(table.columns),*table.astype(object).values.tolist()]
    rows=[[str(v) for v in row] for row in rows]
    successes=[]
    rejected=[]
    paired=[]
    with tempfile.TemporaryDirectory(prefix="h96_ca_r2_compat_",dir=ROOT.parent) as d:
        temp=Path(d)
        test=temp/"test.csv"
        for newline,name in (("\n","LF"),("\r\n","CRLF")):
            write_variant(test,rows,newline)
            compare_csv(test,table)
            successes.append(name)
        # Change only equivalent floating serialization, with one-ULP perturbation.
        import copy
        floats=[j for j,k in enumerate(table.columns) if pd.api.types.is_float_dtype(table[k].dtype)]
        alternate=copy.deepcopy(rows)
        for row in alternate[1:]:
            for j in floats:
                row[j]=format(float(row[j]),".17e")
        j=floats[-1]
        alternate[1][j]=format(np.nextafter(float(rows[1][j]),np.inf),".17e")
        write_variant(test,alternate,"\r\n")
        compare_csv(test,table)
        successes.append("scientific float spelling and one ULP")
        def broken(name,mutate):
            bad=copy.deepcopy(rows)
            mutate(bad)
            write_variant(test,bad,"\n")
            reject(lambda:compare_csv(test,table))
            rejected.append(name)
        columns=list(table.columns)
        broken("date",lambda r:r[1].__setitem__(columns.index("date"),"2022-12-01"))
        broken("label",lambda r:r[1].__setitem__(columns.index("cold"),"9"))
        broken("bool",lambda r:r[1].__setitem__(columns.index("high_non_cold"),"invalid"))
        broken("numeric difference",lambda r:r[1].__setitem__(j,str(float(r[1][j])+1e-7)))
        broken("NaN",lambda r:r[1].__setitem__(j,"nan"))
        broken("Infinity",lambda r:r[1].__setitem__(j,"inf"))
        broken("row ordering",lambda r:r.__setitem__(slice(1,3),r[1:3][::-1]))
        broken("duplicate row",lambda r:r.__setitem__(2,r[1].copy()))
        broken("header",lambda r:r[0].reverse())
        broken("missing row",lambda r:r.pop())
        broken("extra column",lambda r:r[1].append("unexpected"))
        from cold_weights import sampling_audit
        audit=sampling_audit(days,weights,52)
        audit_rows=[list(audit.columns),*[[str(v) for v in row] for row in audit.astype(object).values.tolist()]]
        hj=list(audit.columns).index("plan_sha256")
        audit_rows[1][hj]="changed"
        write_variant(test,audit_rows,"\n")
        reject(lambda:compare_csv(test,audit))
        rejected.append("sample SHA256")
        bad=dict(calibration,lambda_=calibration["lambda_"]+1e-7)
        reject(lambda:compare_json(calibration,bad))
        rejected.append("calibration")
        config=dict(ca.TRAIN,steps=52)
        for arm in ARMS:
            for seed in SEEDS:
                print("R1/R2 parity",arm,seed,flush=True)
                a,b=temp/"R1"/f"{arm}-{seed}",temp/"R2"/f"{arm}-{seed}"
                module.fit(days,weights[arm],a,arm,seed,config,"paired-fixture")
                ca.fit(days,weights[arm],b,arm,seed,config,"paired-fixture")
                left=torch.load(a/"checkpoint.pt",weights_only=False)
                right=torch.load(b/"checkpoint.pt",weights_only=False)
                require(all(equal(left[k],right[k]) for k in ("binding","initial","model","optimizer","rng","step","trace")),
                        "R1/R2 bitwise training")
                paired.append(dict(arm=arm,seed=seed,steps=52,status="BITWISE PASS"))
    result=dict(status="PASS",float_rtol=float(RTOL),float_atol=float(ATOL),accepted=successes,
                rejected=rejected,R1_R2_training=paired,training_math="UNCHANGED",
                old_R1_source_sha256=sha(old_source))
    write_json(ROOT/"COMPATIBILITY_ACCEPTANCE.json",result)

if __name__=="__main__":
    run()
