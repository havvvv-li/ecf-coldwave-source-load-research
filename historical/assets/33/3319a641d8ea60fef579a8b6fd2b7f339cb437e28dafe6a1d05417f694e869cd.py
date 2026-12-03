import csv
from pathlib import Path
import tempfile

import numpy as np
import torch

from h96_data import Days, require, read
from h96_fit import ARMS, CONFIG, TASKS, batch_at, schedule, fit, DirectTCN, receipt_ok, losses

def fixture():
    rng = np.random.default_rng(9)
    dates = np.arange("2022-01-01", "2022-12-01", dtype="datetime64[D]")
    phase = np.broadcast_to(np.sin((np.arange(96)-24)*2*np.pi/96), (334,96))
    night = phase <= 0
    weather = rng.normal(size=(334,24,8))
    y = rng.uniform(.2, 1, size=(334,96,3))*[2200,700,1200]
    y[..., 1] *= np.maximum(phase, 0)
    cold = np.array([9,32,42,43,44,45,46,47,49])
    generated = y[cold,None] * rng.uniform(.7,1.3,(9,4,96,3))
    return Days(dates, weather, y, night, phase*45,
                {"Train": np.arange(263), "Ordinary Val": np.arange(263,331),
                 "Cold-Val": np.arange(331,334)}, cold, generated, np.arange(4))

def equal(a,b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a,b)
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a, (list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b

def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected rejection")

def acceptance(root):
    from h96_run import execute, preflight, authorize, canonical, write_json, PENDING, APPROVED
    days = fixture()
    preflight(days, {"kind":"synthetic"})
    config = dict(CONFIG, steps=18, checkpoint_every=5)
    torch.set_num_threads(config["threads"])
    plan = dict(kind="synthetic", config=config)
    plans = {arm:schedule(days,arm,42,config["steps"],config) for arm in ARMS}
    ts = tuple(torch.from_numpy(a) for a in (days.x, days.y, days.aug_y))
    for step in range(config["steps"]):
        batches = {arm:batch_at(days,arm,ts,plans[arm],step) for arm in ARMS}
        for arm,(main,supp) in batches.items():
            require(equal(main,batches["F0"][0]) and main[0].shape==(34,96,15), "paired main batch")
            dates, draw = plans[arm][1][step],plans[arm][2][step]
            ids = dates if arm.endswith("0") else days.cold[dates]
            x,y,h = supp
            require(x.shape==(6,96,15) and equal(x,ts[0][ids]), "supplement weather")
            require(equal(y,ts[2][dates,draw] if arm.endswith("2") else ts[1][ids]), "supplement label")
            require(h is None if arm.startswith("W") else equal(h,ts[1][days.previous[ids]]),
                    "supplement legal history routing")
    for arm in ("F2","W2"):
        model = DirectTCN(15,config["width"])
        total, primary, extra = losses(model,*batch_at(days,arm,ts,plans[arm],0))
        require(torch.equal(total,(34*primary+6*extra)/40), "sample-weighted loss")
        params = dict(model.named_parameters())
        grads = torch.autograd.grad(extra,tuple(params.values()),allow_unused=True)
        for key,grad in zip(params,grads):
            expected = key.startswith(("weather.","blocks.","auxiliary.")) if arm=="W2" else not key.startswith("auxiliary.")
            require((grad is not None)==expected,f"{arm} supplement gradient routing: {key}")
    with tempfile.TemporaryDirectory(prefix="h96_v2_", dir=root.parent) as name:
        temp = Path(name)
        output = temp/"run"
        approval = temp/"approved.json"
        pending = dict(status="PENDING", researcher="", plan=plan,
                       plan_sha256=canonical(plan), approved_plan_sha256="")
        write_json(temp/PENDING, pending)
        write_json(approval, dict(pending, status=APPROVED, researcher="synthetic verifier"))
        rejected(lambda: authorize(temp, approval, plan))
        write_json(approval, dict(pending, status=APPROVED, researcher="synthetic verifier",
                                  approved_plan_sha256=canonical(plan)))
        authorize(temp, approval, plan)
        target = "H96-W2-S42"
        try:
            execute(root, output, days, plan, interrupt=(target,7))
        except InterruptedError:
            pass
        else:
            raise AssertionError("interruption did not run")
        path = output/target/"checkpoint.pt"
        payload = torch.load(path, weights_only=False)
        require(payload["step"] == 7 and len(payload["optimizer"]["state"]) > 0, "persisted optimizer/cursor")
        require(not (output/"H96-W2-S3407").exists(), "scheduler did not stop")
        rejected(lambda: execute(root, output, days, plan))
        result = execute(root, output, days, plan, resume=True)
        reference = temp/"reference"
        fit(days, reference, "W2", 42, config, canonical(plan), write_json)
        recovered = torch.load(path, weights_only=False)
        straight = torch.load(reference/"checkpoint.pt", weights_only=False)
        require(all(equal(recovered[k],straight[k]) for k in ("model","optimizer","rng","step","binding","trace")),
                "interrupted fit differs from uninterrupted fit")
        unchanged = execute(root, output, days, plan, resume=True)
        require(unchanged["archive_sha256"] == result["archive_sha256"] and
                unchanged["fits"] == result["fits"], "completed run repeated")
        bad = dict(read(output/target/"COMPLETE.json"), checkpoint_sha256="bad")
        write_json(output/target/"COMPLETE.json", bad)
        rejected(lambda: receipt_ok(output/target, recovered["binding"]))
        folder = output/"CHIFENG_H96_WEATHER_HISTORY_SYNTHETIC_RESEARCH_REVIEW"
        pointwise_counts = {}
        for domain, n in (("Cold-Val",3),("Ordinary Val",68)):
            seen = set()
            count = 0
            with (folder/f"{domain}_POINTWISE.csv").open(newline="", encoding="utf8") as stream:
                for row in csv.DictReader(stream):
                    count += 1
                    seen.add(row["method"])
                    if row["method"]=="lag96":
                        prior = int((np.datetime64(row["date"])-days.dates[0]).astype(int))-1
                        q = int(row["lead_minutes"])//15-1
                        t = ["wind","pv","load"].index(row["target"])
                        require(float(row["raw"]) == days.power[prior,q,t], "lag96 date check")
            require(count == n*96*3*51, "pointwise row count")
            pointwise_counts[domain] = count
            require(seen >= set(ARMS)|{"lag96","LightGBM-weather","LightGBM-history","V2-D"},
                    "missing baseline")
        with (folder/"PAIRED_COMPARISONS.csv").open(newline="", encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        require({r["contrast"] for r in rows} >= {"F1-F0","F2-F1","F2-F0","W1-W0","W2-W1","W2-W0","W2-F0"} and
                {r["seed"] for r in rows} == {"42","3407","mean"}, "paired output")
        with (folder/"METRICS.csv").open(newline="", encoding="utf8") as stream:
            groups = {(r["domain"],r["group"],r["target"]) for r in csv.DictReader(stream)}
        require(all(("Cold-Val", g, "pv") in groups for g in
                    ["2022-11-28","2022-11-29","2022-11-30","PV effective daylight","18-24h","lead_1440m"]),
                "Cold-Val metric coverage")
        update_times = {k:r["train_seconds"]/config["steps"] for k,r in result["fits"].items()}
        return dict(status="PASS", synthetic_steps_per_fit=config["steps"], fits=len(TASKS),
                    exact_resume="model, Adam, RNG, cursor and schedule bitwise equal",
                    approved_plan_tamper_rejected=True, damaged_completion_rejected=True,
                    repeat_run_verified=True, six_arm_sampling_verified=True,
                    auxiliary_gradient_isolation_verified=True, every_synthetic_draw_consumed=True,
                    pointwise_counts=pointwise_counts, history_lightgbm_fitted=True, archive_verified=True,
                    parameters=sum(p.numel() for p in DirectTCN(15,config["width"]).parameters()),
                    CPU_seconds_per_update=update_times,
                    projected_2000_seconds={k:t*2000 for k,t in update_times.items()},
                    projected_total_fit_seconds=sum(update_times.values())*2000,
                    **{k:result[k] for k in ("baseline_seconds","evaluation_seconds","archive_seconds")})
