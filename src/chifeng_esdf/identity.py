"""Artifact binding and fail-closed execution gates."""
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import torch
from data import HERE, digest, config


def identity():
    paths = sorted(HERE.glob("*.py")) + [HERE/name for name in (
        "config.json","DATA_MANIFEST.json","INTEGRATED_RESEARCH_PROTOCOL.md","RESEARCH_DECISION_LEDGER.md",
        "CHIFENG_ESDF_V3_UNIFIED_TASKBOOK.md","PARTITION_POLICY.json")]
    return dict(code={p.name:digest(p) for p in paths},
                data={key:value for key,value in config().items() if key.endswith("_sha256")},
                label_version=config()["t05_label_version"],
                runtime=dict(python=platform.python_version(),torch=str(torch.__version__),
                             cuda=torch.version.cuda,numpy=np.__version__,scipy=scipy.__version__))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(path)


def authorize(path, stage, **scope):
    expected = dict(status="RESEARCHER_APPROVED_"+stage,identity=identity(),scope=scope)
    if read_json(path) != expected:
        raise ValueError(f"Missing matching approval for {stage}")
    return expected


def save_checkpoint(path, state, binding):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(state,binding=binding),tmp)
    tmp.replace(path)
    write_json(path.with_suffix(".sha256.json"),digest(path))


def load_checkpoint(path, binding, device):
    if read_json(path.with_suffix(".sha256.json")) != digest(path):
        raise ValueError("Checkpoint digest mismatch")
    state = torch.load(path,map_location=device,weights_only=True)
    if state["binding"] != binding:
        raise ValueError("Checkpoint identity mismatch")
    return state


def freeze_selection(path, selection_path):
    selection = read_json(selection_path)
    approval = read_json(path)
    length = approval.get("scope", {}).get("length")
    if (selection["identity"]!=identity() or type(length) is not int
            or length not in config()["lookbacks"] or str(length) not in selection["comparisons"]
            or selection["status"]!="AWAITING_JOINT_L_REVIEW"):
        raise ValueError("Selection or approved L differs")
    scaler = Path(selection_path).parent/"forecast_scaler.json"
    if digest(scaler)!=selection["scaler_sha256"]:
        raise ValueError("Forecast scaler differs")
    authorize(path,"FREEZE_L",selection_sha256=digest(selection_path),length=length,
              forecast_scaler_sha256=digest(scaler))
    return length


def verified_result(path, binding):
    if not path.is_file():
        return None
    if read_json(path.with_suffix(".sha256.json"))!=digest(path):
        raise ValueError("Result file digest mismatch")
    result = read_json(path)
    if result["binding"]!=binding:
        raise ValueError("Result identity mismatch")
    return result
