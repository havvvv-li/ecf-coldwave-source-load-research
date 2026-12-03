import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import lightgbm
import numpy as np
import torch

from h96_data import Days, load, read, require, sha
from h96_fit import ARMS, CONFIG, TASKS, fit, schedule
from h96_reference import REFERENCE, REFERENCE_SHA, reference, transition_diagnostics
from h96_review import review

PENDING = "H96_WH_APPROVAL_PENDING.json"
APPROVED = "RESEARCHER_APPROVED_H96_WEATHER_HISTORY_V2"
FORMAL = "CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_FORMAL_V2"

def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)

def canonical(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def bind(root, identities):
    sources = [*sorted((root/"src").glob("*.py")), root/"H96_PROTOCOL.md", root/"H96_FIT_MATRIX.csv"]
    require(sha(root/REFERENCE)==REFERENCE_SHA, "historical results changed")
    return dict(protocol="H96 weather-history Oracle-weather", assets=dict(identities, **{REFERENCE:REFERENCE_SHA}),
                sources={p.relative_to(root).as_posix(): sha(p) for p in sources},
                config=CONFIG, tasks=[dict(arm=a, seed=s) for a,s in TASKS], output=FORMAL,
                domains=["Cold-Val", "Ordinary Val"], final_test="SEALED",
                runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                             numpy=np.__version__, lightgbm=lightgbm.__version__, device="cpu"))

def authorize(root, approval, plan):
    pending, approved = read(root/PENDING), read(approval)
    require(pending == dict(status="PENDING", researcher="", plan=plan,
                           plan_sha256=canonical(plan), approved_plan_sha256=""), "frozen plan changed")
    require(isinstance(approved.get("researcher"), str) and approved["researcher"].strip(), "researcher required")
    expected = dict(pending, status=APPROVED, researcher=approved["researcher"],
                    approved_plan_sha256=pending["plan_sha256"])
    require(approved == expected, "approval does not bind the current plan")

@contextlib.contextmanager
def lock(output):
    with (output / ".run.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def execute(root, output, days, plan, resume=False, interrupt=None):
    config = plan["config"]
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    with lock(output):
        identity = output / "RUN_IDENTITY.json"
        binding = canonical(plan)
        if identity.exists():
            require(resume and read(identity) == {"plan_sha256": binding, "plan": plan},
                    "existing output requires --resume and a matching identity")
        else:
            require(not resume and all(p.name == ".run.lock" for p in output.iterdir()),
                    "no matching initialized run to resume, or output is occupied")
            write_json(identity, dict(plan_sha256=binding, plan=plan))
        receipts = {}
        for arm, seed in TASKS:
            task = f"H96-{arm}-S{seed}"
            print(task, flush=True)
            receipts[task] = fit(days, output/task, arm, seed, config, binding, write_json,
                                 interrupt[1] if interrupt and interrupt[0] == task else None)
        for seed in (42, 3407):
            group = {arm: receipts[f"H96-{arm}-S{seed}"] for arm in ARMS}
            for field in ("initialization", "main_schedule", "real_exposures","enhanced_exposures"):
                require(len({r[field] for r in group.values()})==1, f"shared six-arm {field}")
            for pair in (("F0","W0"),("F1","F2"),("W1","W2")):
                require(group[pair[0]]["shared_input_schedule"]==group[pair[1]]["shared_input_schedule"],
                        f"supplement pairing {pair}")
            for arm, receipt in group.items():
                require(receipt["enhanced_exposures"]==config["steps"]*6 and
                        receipt["real_exposures"]==config["steps"]*34, "exposure counts")
                if arm.endswith("2"):
                    require(np.min(receipt["effective_cold_draw_exposure"])>0, "draw coverage")
        finish = review(root, output, days, config, binding, receipts, write_json,
                        synthetic=plan.get("kind")=="synthetic")
        result = dict(status="COMPLETE", plan_sha256=binding, fits=receipts, **finish)
        if not (output/"COMPLETE.json").exists():
            write_json(output/"COMPLETE.json", result)
        return result

def preflight(days, identities):
    train, ordinary, cold = (days.domains[k] for k in ("Train", "Ordinary Val", "Cold-Val"))
    requested = [ordinary[0], *cold]
    expected = ["2022-09-20", "2022-11-27", "2022-11-28", "2022-11-29"]
    actual = [str(days.dates[days.previous[i]]) for i in requested]
    require(actual == expected, f"evaluation history mismatch: {actual}")
    exposures = {}
    for seed in (42, 3407):
        plans = {arm: schedule(days,arm,seed,CONFIG["steps"],CONFIG) for arm in ARMS}
        require(all(np.array_equal(plans["F0"][0],s[0]) for s in plans.values()), "main schedules differ")
        for pair in (("F0","W0"),("F1","F2"),("W1","W2"),("F2","W2")):
            require(all(np.array_equal(a,z) for a,z in zip(plans[pair[0]],plans[pair[1]])), f"pair {pair}")
        c = plans["F2"]
        counts = np.zeros((9,4), dtype=int)
        np.add.at(counts, (c[1].ravel(), c[2].ravel()), 1)
        require(counts.sum()==12000 and counts.min()>0 and np.ptp(counts.sum(1))<=1, "exposure budget")
        exposures[seed] = counts.tolist()
    require(np.all(np.isin(days.cold,days.history_train)), "cold history support")
    return dict(hashes=identities, domain_days=list(map(len, (train,ordinary,cold))),
                last_date=str(days.dates[-1]), WCSL_days=list(map(str, days.dates[days.cold])),
                WCSL_draws=list(map(int,days.draw)), WCSL_trajectories=36,
                evaluation_history={str(days.dates[i]): str(days.dates[days.previous[i]]) for i in requested},
                D_train_days=len(days.history_train), train_only=days.transforms,
                planned_draw_exposures=exposures)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "freeze", "run", "synthetic"])
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evidence",type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.command == "synthetic":
        from h96_test import acceptance
        result = acceptance(root)
        if args.evidence:
            write_json(args.evidence,result)
        print(json.dumps(result, indent=2))
        return
    if args.command == "run":
        require(args.approval is not None, "--approval is required")
    days, identities = load(root)
    plan = bind(root, identities)
    evidence = preflight(days, identities)
    if args.command in ("preflight","freeze"):
        evidence["V2_reference"] = {
            domain: len(reference(root,days,domain)) for domain in ("Cold-Val","Ordinary Val")
        }
        evidence["F2_transitions"] = transition_diagnostics(days)
    if args.command == "freeze":
        with (root/PENDING).open("x", encoding="utf-8") as stream:
            json.dump(dict(status="PENDING", researcher="", plan=plan, plan_sha256=canonical(plan),
                           approved_plan_sha256=""), stream, indent=2)
    elif args.command == "preflight":
        if args.evidence:
            write_json(args.evidence,evidence)
        print(json.dumps({k:v for k,v in evidence.items() if k!="F2_transitions"}, indent=2))
    else:
        authorize(root, args.approval, plan)
        result = execute(root, root.parent/FORMAL, days, plan, args.resume)
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
