"""Pinned Chifeng XLSX reader, decoding only whitelisted worksheet rows."""
import csv
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
WEATHER = ["气温℃", "湿度%", "气压hPa", "降水量mm/h", "地面风速m/s", "风向°", "散射辐射W/m^2"]
POWER = ["风电功率", "光伏功率", "负荷"]
COLUMNS = dict(zip("KLMNOPQRST", WEATHER + POWER))


def digest(path):
    with open(path, "rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
        return h.hexdigest()


def config():
    return json.loads((HERE / "config.json").read_text(encoding="utf-8"))


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected bytes at {path}")


def index_plan(cfg):
    root = Path(os.environ["ECF_LOCAL_INPUT_ROOT"])
    candidate = root / "CHIFENG_COLD_DAY_VALIDATION_CANDIDATES_v1.csv"
    labels = root / "ecf_b2_formal_20261106/CHIFENG/DAILY_ECF_RESULTS.csv"
    require_hash(candidate, cfg["candidate_sha256"])
    require_hash(labels, cfg["b2_sha256"])
    require_hash(root / "ecf_b2_formal_20261106.zip", cfg["b2_zip_sha256"])
    policy = json.loads((HERE/"PARTITION_POLICY.json").read_text(encoding="utf-8"))
    cold = policy["cold_val"]
    cutoff = policy["final_test"]["start"]
    if (cold != ["2022-11-28","2022-11-29","2022-11-30"] or cold != cfg["cold_val"]
            or date.fromisoformat(cutoff)!=date.fromisoformat(cold[-1])+timedelta(days=1)):
        raise ValueError("Candidate partition policy mismatch")
    plan = {}
    for offset in range(365):
        day = (date(2022, 1, 1) + timedelta(days=offset)).isoformat()
        if day >= cutoff:
            break
        source = "Train" if day <= "2022-09-20" else ("Validation" if day <= "2022-10-19" else "Test")
        analysis = "Train" if source=="Train" else ("Cold-Val" if day in cold else "Validation")
        plan[day] = dict(date=day, source_split=source, analysis_split=analysis, first_excel_row=2+96*offset)
    authorized = {day.encode():day for day in plan}
    with labels.open("rb") as stream:
        header = stream.readline().decode("utf-8-sig")
        for line in stream:
            key = line.split(b",", 1)[0]
            if key not in authorized:
                raise ValueError("Unexpected B2 date in authorized prefix")
            day = authorized[key]
            label = next(csv.DictReader([header, line.decode("utf-8")]))
            expected = plan[day]["source_split"]
            if label["split"] != expected or label["T05_scheme"] != "Train":
                raise ValueError(f"B2 partition mismatch {day}")
            plan[day].update(label={"COLD": 1, "NONCOLD": 0, "UNDETERMINED": -1}[label["cold_label"]],
                             t05_train=label["T05_train"])
            if day==cold[-1]:
                break
    if any("label" not in row for row in plan.values()):
        raise ValueError("Missing B2 date")
    if [r["date"] for r in plan.values() if r["source_split"]=="Test" and r["label"]==1]!=cold:
        raise ValueError("First three B2 cold target days differ")
    return list(plan.values())


def read_authorized(cfg, plan):
    if plan != index_plan(cfg):
        raise ValueError("Only the pinned chronological candidate plan can be decoded")
    workbook = os.environ["ECF_CHIFENG_WORKBOOK"]
    require_hash(workbook, cfg["workbook_sha256"])
    allowed = {r["first_excel_row"]+i: (j, i) for j, r in enumerate(plan) for i in range(96)}
    values = np.full((len(plan), 96, 10), np.nan)
    seen = set()
    with ZipFile(workbook) as archive:
        # Read only the worksheet prefix through the last authorized row. The file hash
        # above is a separate byte-level integrity check without cell decoding.
        end_marker = f'<row r="{max(allowed)}"'.encode()
        xml = bytearray()
        start = -1
        with archive.open("xl/worksheets/sheet1.xml") as sheet:
            while chunk := sheet.read(65536):
                previous = len(xml)
                xml.extend(chunk)
                if start<0:
                    start = xml.find(end_marker,max(0,previous-len(end_marker)))
                if start>=0:
                    close = xml.find(b"</row>",start)
                    if close>=0:
                        del xml[close+len(b"</row>"):]
                        break
            else:
                raise ValueError("Missing final authorized worksheet row")
        strings = archive.read("xl/sharedStrings.xml")
        shared = list(re.finditer(rb"<si(?: [^>]*)?>.*?</si>",strings,re.S))
        decoded = {}

        def shared_value(index):
            if index not in decoded:
                item = ET.fromstring(shared[index].group())
                decoded[index] = "".join(t.text or "" for t in item.iter("t"))
            return decoded[index]
        for match in re.finditer(rb'<row r="(\d+)"[^>]*>', xml):
            row = int(match[1])
            if row != 1 and row not in allowed:
                continue
            close = xml.index(b"</row>", match.end())
            cells = {}
            for cell in ET.fromstring(b"<row>"+xml[match.end():close]+b"</row>"):
                col = re.match("[A-Z]+", cell.attrib["r"])[0]
                entry = cell.findtext("v")
                if entry is not None:
                    cells[col] = shared_value(int(entry)) if cell.attrib.get("t") == "s" else entry
            if row == 1:
                if any(cells.get(col) != name for col, name in COLUMNS.items()):
                    raise ValueError("Workbook channel mapping differs")
                continue
            if row in seen:
                raise ValueError("Duplicate worksheet row")
            seen.add(row)
            j, i = allowed[row]
            if cells.get("A") != plan[j]["date"].replace("-", "") or abs(float(cells["B"])*96-i)>1e-6:
                raise ValueError(f"Unexpected native timestamp at Excel row {row}")
            for k, col in enumerate(COLUMNS):
                value = cells.get(col, "")
                values[j, i, k] = float(value) if value not in {"", "-"} else np.nan
    if seen != allowed.keys():
        raise ValueError("Missing approved timestamp row")
    blocks = values[..., :7].reshape(len(plan), 24, 4, 7)
    if not np.array_equal(blocks, np.repeat(blocks[:, :, :1], 4, axis=2), equal_nan=True):
        raise ValueError("Hourly replication identity differs")
    return encode_wind(blocks[:, :, 0]), values[..., 7:]


def encode_wind(weather):
    angle = np.deg2rad(weather[..., 5:6])
    return np.concatenate((weather[..., :5], np.sin(angle), np.cos(angle), weather[..., 6:]), -1)


def decode_wind(weather):
    angle = np.rad2deg(np.arctan2(weather[..., 5:6], weather[..., 6:7])) % 360
    return np.concatenate((weather[..., :5], angle, weather[..., 7:]), -1)


def timestamps(day, minutes, slots):
    start = np.datetime64(day, "m")
    return start + np.arange(slots)*np.timedelta64(minutes, "m")


def fit_scaler(array, splits, weather=False):
    selected = array[np.asarray(splits) == "Train"]
    selected = np.where(np.isfinite(selected), selected, np.nan)
    low = np.nanmin(selected, axis=(0, 1))
    high = np.nanmax(selected, axis=(0, 1))
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Missing Train channel")
    if weather:
        low[5:7], high[5:7] = -1, 1
    return low, np.where(high==low,1.,high-low)


def normalize(array, mean, std):
    mask = np.isfinite(array)
    return np.where(mask, (array-mean)/std, 0.).astype("float32"), mask


def inverse(array, mean, std, mask=None):
    restored = array*std+mean
    return restored if mask is None else np.where(mask, restored, np.nan)
