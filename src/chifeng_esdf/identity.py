"""Artifact binding and fail-closed execution gates."""
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import torch
from data import HERE, digest, config


def identity():
    normative = (
        "config.json","DATA_MANIFEST.json","PARTITION_POLICY.json","PRETRAIN_FINAL_RESEARCH_PROTOCOL.md",
        "CLASSIFIER_POSITIVE_VALIDATION_PROTOCOL.md","TRAINING_CONFIG.md","ECF_THREE_DAY_GUIDANCE_INTERFACE.md",
        "L_PLUS_96_GENERATION_INTERFACE.md","SCALER_BOUNDARY_PROTOCOL.md","WEATHER_TIME_ALIGNMENT_AUDIT.md",
        "GENERATION_QUALITY_EVALUATION_PROTOCOL.md","DOWNSTREAM_AUGMENTATION_PROTOCOL.md",
        "FORECAST_H1_L_SELECTION_PROTOCOL.md","RESEARCH_DECISION_LEDGER.md","CHIFENG_ESDF_V3_UNIFIED_TASKBOOK.md",
        "ABC_APPROVAL_PROTOCOL.md")
    paths = sorted(HERE.glob("*.py")) + [HERE/n for n in normative]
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


def setup_scope():
    cfg=config()
    length=cfg["formal_length"]
    if length!=96:
        raise ValueError("This approval interface is restricted to the L=96 first run")
    return dict(length=length,partition_scope=cfg["partition_scope"],seeds=cfg["seeds"],
                weather_shape=[48,8],power_shape=[192,3],target_windows=96)


def freeze_setup(path):
    scope=setup_scope()
    record=read_json(path)
    if record.get("status")=="RESEARCHER_APPROVED_ESDF_ABC_PIPELINE":
        root=Path(record["scope"]["output_root"])
        authorize(path,"ESDF_ABC_PIPELINE",**abc_scope(root))
    else:
        authorize(path,"ESDF_SETUP_FREEZE",**scope)
    return scope["length"]


def verified_result(path, binding):
    if not path.is_file():
        return None
    if read_json(path.with_suffix(".sha256.json"))!=digest(path):
        raise ValueError("Result file digest mismatch")
    result = read_json(path)
    if result["binding"]!=binding:
        raise ValueError("Result identity mismatch")
    return result


def abc_scope(root):
    return dict(setup=setup_scope(),stages=["A","B","C"],variants=["M0","M1"],
                guidance=config()["guidance"],sequences_per_combination=36,
                output_root=Path(root).resolve().as_posix())


def finite_gradients(model):
    checks=[p.grad.isfinite().all() for p in model.parameters() if p.grad is not None]
    return bool(checks) and bool(torch.stack(checks).all())
