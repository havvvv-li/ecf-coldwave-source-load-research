import csv
import itertools
import os
import time
import zipfile

import numpy as np
from lightgbm import LGBMRegressor

from h96_data import TARGETS, grid, project, require, sha, read
from h96_fit import TASKS, predict

def csv_file(path, rows):
    iterator = iter(rows)
    first = next(iterator)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, first.keys())
        writer.writeheader()
        writer.writerows(itertools.chain([first], iterator))

def lightgbm(days, count):
    train = days.domains["Train"]
    x, y = days.x[train].reshape(-1, days.x.shape[-1]), days.y[train].reshape(-1, 3)
    return [LGBMRegressor(n_estimators=count, learning_rate=.05, num_leaves=15,
                          min_child_samples=100, random_state=42, n_jobs=2,
                          deterministic=True, force_col_wise=True, verbosity=-1).fit(x, y[:, j])
            for j in range(3)]

def point_rows(days, domain, ids, predictions):
    dates = days.dates[ids]
    times = grid(dates, 96, 15)
    for (method, seed), (raw, phys) in predictions.items():
        for d, q, t in itertools.product(range(len(ids)), range(96), range(3)):
            yield dict(domain=domain, method=method, seed=seed, date=str(dates[d]),
                       target_time=str(times[d, q]), issue_time=str(times[d, 0] - np.timedelta64(15, "m")),
                       lead_minutes=(q+1)*15, target=TARGETS[t], truth=days.power[ids[d], q, t],
                       raw=raw[d, q, t], phys=phys[d, q, t], night=int(days.night[ids[d], q]),
                       pv_effective=int(not days.night[ids[d], q] and
                                        days.power[ids[d], q, 1] > days.pv_threshold))

def metrics(days, domain, ids, predictions):
    truth = days.power[ids]
    full = np.ones(truth.shape[:2], bool)
    groups = {"all": full, "PV effective daylight": (~days.night[ids]) & (truth[..., 1] > days.pv_threshold)}
    for h in range(0, 24, 6):
        mask = np.zeros_like(full)
        mask[:, h*4:(h+6)*4] = True
        groups[f"{h:02}-{h+6:02}h"] = mask
    for q in range(96):
        mask = np.zeros_like(full)
        mask[:, q] = True
        groups[f"lead_{(q+1)*15:04}m"] = mask
    for i, day in enumerate(days.dates[ids]):
        mask = np.zeros_like(full)
        mask[i] = True
        groups[str(day)] = mask
        groups[f"{day} PV effective daylight"] = mask & groups["PV effective daylight"]
    for (method, seed), prediction in predictions.items():
        for view, estimate in zip(("raw", "phys"), prediction):
            delta = estimate - truth
            true_ramp, model_ramp = np.diff(truth, axis=1), np.diff(estimate, axis=1)
            for group, mask in groups.items():
                e = delta[mask]
                row = dict(domain=domain, method=method, seed=seed, view=view, group=group,
                           target="joint", n=len(e), mae=None, rmse=None, bias=None,
                           normalized_mae=None, peak_mae=None, energy_mae=None,
                           ramp_delta_mae=None, ramp_level_mae=None, non_ramp_level_mae=None)
                pv_only = "effective daylight" in group
                if not len(e):
                    yield dict(row, target="pv") 
                    continue
                if not pv_only:
                    yield dict(row, normalized_mae=float(np.mean(np.abs(e) / days.span)))
                for t in ([1] if pv_only else range(3)):
                    et = e[:, t]
                    specific = dict(row, target=TARGETS[t], mae=float(np.abs(et).mean()),
                                    rmse=float(np.sqrt(np.mean(et**2))), bias=float(et.mean()),
                                    normalized_mae=float(np.abs(et).mean()/days.span[t]))
                    if np.any(mask.all(axis=1)):
                        daymask = mask.all(axis=1)
                        ry, rp = true_ramp[daymask, :, t], model_ramp[daymask, :, t]
                        ramp = np.abs(ry) > days.ramp[t]
                        levels = np.abs(delta[daymask, 1:, t])
                        specific.update(
                            peak_mae=float(np.abs(estimate[daymask, :, t].max(1)-truth[daymask, :, t].max(1)).mean()),
                            energy_mae=float(np.abs(delta[daymask, :, t].sum(1)*.25).mean()),
                            ramp_delta_mae=float(np.abs(rp-ry).mean()),
                            ramp_level_mae=float(levels[ramp].mean()) if ramp.any() else None,
                            non_ramp_level_mae=float(levels[~ramp].mean()) if (~ramp).any() else None)
                    yield specific

def compare(rows):
    by_key = {(r["domain"], r["method"], r["seed"], r["group"], r["target"]): r
              for r in rows if r["view"] == "phys"}
    all_rows = []
    pairs = [("B", "A"), ("C", "B"), ("C", "A"), ("D", "A")]
    pairs += list(itertools.product("ABCD", ("lag96", "LightGBM")))
    for (domain, _, seed, group, target), lhs in by_key.items():
        for a, b in pairs:
            if lhs["method"] != a:
                continue
            rhs = by_key[(domain, b, seed if b in "ABCD" and len(b) == 1 else 0, group, target)]
            record = dict(domain=domain, contrast=f"{a}-{b}", seed=seed, group=group, target=target)
            for metric in ("mae", "normalized_mae", "rmse", "bias", "peak_mae", "energy_mae",
                           "ramp_delta_mae", "ramp_level_mae", "non_ramp_level_mae"):
                record[metric+"_delta"] = (lhs[metric]-rhs[metric]
                                           if lhs[metric] is not None and rhs[metric] is not None else None)
            all_rows.append(record)
    for group, group_rows in itertools.groupby(sorted(all_rows, key=summary_key), key=summary_key):
        first, second = list(group_rows)
        yield first
        yield second
        yield dict(first, seed="mean", **{k: (first[k]+second[k])/2 if first[k] is not None
                                          and second[k] is not None else None
                                          for k in first if k.endswith("_delta")})

def summary_key(row):
    return tuple(row[k] for k in ("domain", "contrast", "group", "target"))

def review(root, output, days, config, binding, receipts, write_json):
    folder = output / "CHIFENG_H96_DAYAHEAD_PILOT_RESEARCH_REVIEW"
    verify = folder / "RESEARCH_COMPLETE.json"
    archive = output / (folder.name + ".zip")
    if verify.exists():
        report = read(verify)
        require(report["binding"] == binding and report["fits"] == receipts, "review binding")
        require({p.name: sha(p) for p in folder.iterdir() if p.is_file() and p != verify}
                == report["members"], "review member identity")
    else:
        folder.mkdir(exist_ok=True)
        started = time.perf_counter()
        models = lightgbm(days, config["lightgbm_trees"])
        for model, target in zip(models, TARGETS):
            model.booster_.save_model(str(folder / f"lightgbm_{target}.txt"))
        baseline_seconds = time.perf_counter() - started
        evaluation_start = time.perf_counter()
        rows = []
        for domain in ("Cold-Val", "Ordinary Val"):
            ids = days.domains[domain]
            x = days.x[ids].reshape(-1, days.x.shape[-1])
            baseline = np.column_stack([model.booster_.predict(x, num_threads=2) for model in models])
            raw = {("lag96", 0): days.power[days.previous[ids]],
                   ("LightGBM", 0): baseline.reshape(-1, 96, 3)*days.yscale+days.ymean}
            for arm, seed in TASKS:
                path = output / f"H96-{arm}-S{seed}" / "checkpoint.pt"
                raw[(arm, seed)] = predict(days, path, arm == "D", config, ids)
            require(all(np.isfinite(p).all() for p in raw.values()), "nonfinite prediction")
            predictions = {k: (p, project(p, days.night[ids])) for k, p in raw.items()}
            csv_file(folder / f"{domain}_POINTWISE.csv", point_rows(days, domain, ids, predictions))
            rows.extend(metrics(days, domain, ids, predictions))
        csv_file(folder / "METRICS.csv", rows)
        csv_file(folder / "PAIRED_COMPARISONS.csv", compare(rows))
        aggregate = {(r["method"], r["seed"], r["target"], r["domain"]): r for r in rows
                     if r["view"] == "phys" and r["group"] == "all"}
        csv_file(folder / "DOMAIN_GAPS.csv",
                 (dict(method=m, seed=s, target=t,
                       ordinary_val=aggregate[(m,s,t,"Ordinary Val")]["normalized_mae"],
                       cold_val=r["normalized_mae"],
                       cold_minus_ordinary=r["normalized_mae"]-aggregate[(m,s,t,"Ordinary Val")]["normalized_mae"])
                  for (m,s,t,d), r in aggregate.items() if d == "Cold-Val"))
        write_json(folder / "TRAIN_TRANSFORMS.json", days.transforms)
        (folder / "START_HERE.md").write_text(
            "# H96 Oracle-weather review\n\nMETRICS.csv starts with Cold-Val. Compare paired seeds and dates in "
            "PAIRED_COMPARISONS.csv. Negative error deltas favor the first arm. Treat the three consecutive "
            "Cold-Val days as one short process and the 96 slots as repeated measurements within a day.\n",
            encoding="utf-8")
        report = dict(binding=binding, fits=receipts, baseline_seconds=baseline_seconds,
                      evaluation_seconds=time.perf_counter()-evaluation_start,
                      members={p.name: sha(p) for p in folder.iterdir() if p.is_file()})
        write_json(verify, report)
    start = time.perf_counter()
    if not archive.exists():
        tmp = archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(folder.iterdir()):
                z.write(path, folder.name + "/" + path.name)
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None and all(z.read(folder.name+"/"+p.name) == p.read_bytes()
                                                for p in folder.iterdir()), "review archive integrity")
        os.replace(tmp, archive)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and set(z.namelist()) == {folder.name+"/"+p.name for p in folder.iterdir()}
                and all(z.read(folder.name+"/"+p.name) == p.read_bytes() for p in folder.iterdir()),
                "existing review archive mismatch")
    return dict(baseline_seconds=report["baseline_seconds"], evaluation_seconds=report["evaluation_seconds"],
                archive_seconds=time.perf_counter()-start, archive_sha256=sha(archive))
