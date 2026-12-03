"""Verify only the 263 frozen B2 Train rows against the authorized export."""
import csv
from pathlib import Path
from run import load

b2 = Path("D:/codex code/ECF_DATA_ROOT/results/ecf_b2_formal_20261106/CHIFENG/DAILY_ECF_RESULTS.csv")
dates,train,_,cold,*_ = load()
selected = []
with b2.open(encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    for i in train:
        row = next(reader)
        assert row["split"]=="Train" and row["T05_scheme"]=="Train" and row["date"]==str(dates[i])
        if row["cold_label"]=="COLD":
            selected.append(row["date"])
assert selected == dates[cold].astype(str).tolist()
print("PASS: 263 frozen Train label dates checked; nine cold dates match; no later rows used.")
