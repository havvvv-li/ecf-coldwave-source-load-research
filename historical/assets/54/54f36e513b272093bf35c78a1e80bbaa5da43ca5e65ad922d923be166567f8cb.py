"""Typed frozen allocation validation shared by preflight and formal run."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from h96_data import require,read

RTOL=8*np.finfo(np.float64).eps
ATOL=8*np.finfo(np.float64).eps

def compare_csv(path,expected):
    path=Path(path)
    with path.open("r",encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.reader(stream,strict=True))
    columns=list(expected.columns)
    require(rows and rows[0]==columns,f"{path.name}: column identity/order")
    data=rows[1:]
    require(len(data)==len(expected) and all(len(r)==len(columns) for r in data),
            f"{path.name}: row count or malformed row")
    floats=0
    max_absolute=0.
    for j,column in enumerate(columns):
        actual=[r[j] for r in data]
        if pd.api.types.is_float_dtype(expected[column].dtype):
            try:
                # Python correctly rounded float parsing avoids pandas' default CSV parser precision.
                parsed=np.array([float(v) for v in actual],dtype=np.float64)
            except (ValueError,OverflowError) as error:
                raise ValueError(f"{path.name}: invalid float column {column}") from error
            reference=expected[column].to_numpy(dtype=np.float64)
            require(np.isfinite(reference).all() and np.isfinite(parsed).all(),
                    f"{path.name}: nonfinite {column}")
            close=np.isclose(parsed,reference,rtol=RTOL,atol=ATOL,equal_nan=False)
            if not close.all():
                i=int(np.flatnonzero(~close)[0])
                raise ValueError(f"{path.name}: {column} row {i+2} frozen={parsed[i]!r} recomputed={reference[i]!r}")
            floats+=len(reference)
            max_absolute=max(max_absolute,float(np.max(np.abs(parsed-reference))) if len(reference) else 0.)
        else:
            # Dates, labels, bools, counters, seeds and sample hashes are exact and ordered.
            required=[str(v) for v in expected[column]]
            if actual!=required:
                i=next(i for i,(a,b) in enumerate(zip(actual,required)) if a!=b)
                raise ValueError(f"{path.name}: exact field {column} row {i+2}")
    return dict(file=path.name,rows=len(expected),columns=columns,float_values=floats,
                max_absolute_error=max_absolute,rtol=float(RTOL),atol=float(ATOL),
                discrete_fields="exact spelling/value/order",status="PASS")

def compare_json(expected,actual,path="calibration"):
    require(type(expected)==type(actual),f"{path}: JSON type")
    if isinstance(expected,dict):
        require(expected.keys()==actual.keys(),f"{path}: JSON keys")
        for key in expected:
            compare_json(expected[key],actual[key],path+"."+key)
    elif isinstance(expected,list):
        require(len(expected)==len(actual),f"{path}: JSON count")
        for i,(left,right) in enumerate(zip(expected,actual)):
            compare_json(left,right,path+f"[{i}]")
    elif isinstance(expected,float):
        require(np.isfinite(expected) and np.isfinite(actual) and
                np.isclose(expected,actual,rtol=RTOL,atol=ATOL),f"{path}: numeric value")
    else:
        require(expected==actual,f"{path}: exact value")

def validate(root,table,audit,calibration):
    checks=[compare_csv(root/"C_R_TRAIN_SEVERITY.csv",table),
            compare_csv(root/"SAMPLING_AND_WEIGHT_AUDIT.csv",audit)]
    compare_json(calibration,read(root/"TRAIN_ONLY_WEIGHT_CALIBRATION.json"))
    return dict(status="PASS",csv=checks,calibration="PASS",
                policy="IEEE float64 tolerance 8 eps relative + 8 eps absolute; all discrete fields exact")
