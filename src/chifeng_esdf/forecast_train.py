"""Gated 42-arm history selection and paired enhancement training."""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from augmentation_adapter import TrainingWindows, load_generated, scenarios, verify_augmentation_arm
from data import config, digest
from forecast_evaluate import metrics, daily_errors, persistence, compare_lengths, SEEDS
from forecast_model import ForecastTCN, RECEPTIVE_FIELD
from forecast_scaler import ForecastScaler
from identity import authorize, freeze_selection, identity, load_checkpoint, read_json, save_checkpoint, write_json, verified_result
from pipeline_data import Development
from weather_alignment import L_VALUES
from device_windows import DeviceWindows

TARGETS = ("wind","pv","load")


@torch.no_grad()
def predict(model, windows, scaler, target, device, prepared=None):
    valid = np.flatnonzero(windows.target_valid[:,target])
    if prepared is None:
        prepared = DeviceWindows([windows],[valid],scaler,target,device)
    predictions = []
    model.eval()
    for start in range(0,len(valid),128):
        x = prepared.validation_batch(start,start+128)
        predictions.append(model(x))
    idx = windows.index[valid]
    return windows.times[idx],windows.power[idx,target],scaler.inverse(torch.cat(predictions).cpu().numpy() if predictions else np.empty(0),target)


def train_arm(path, binding, dataset, ordinary, cold, scaler, cfg, device, resume):
    path.mkdir(parents=True,exist_ok=True)
    complete = verified_result(path/"report.json",binding)
    if complete is not None:
        checkpoint = path/"best.pt"
        if digest(checkpoint)!=complete["checkpoint_sha256"]:
            raise ValueError("Completed forecast checkpoint differs")
        load_checkpoint(checkpoint,binding,device)
        return complete
    seed, target = binding["seed"],dataset.target
    torch.manual_seed(seed)
    model = ForecastTCN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=cfg["lr_factor"],
                                                          patience=cfg["scheduler_patience"])
    best, start, stale = math.inf, 0, 0
    latest, best_path = path/"latest.pt", path/"best.pt"
    if latest.exists():
        if not resume:
            raise ValueError("Existing forecast checkpoint requires --resume")
        state = load_checkpoint(latest,binding,device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start,best,stale = state["epoch"]+1,state["best"],state["stale"]
    if not len(dataset):
        raise ValueError("Empty training support")
    began = time.perf_counter()
    training = DeviceWindows(dataset.windows,dataset.rows,scaler,target,device)
    ordinary_prepared = DeviceWindows([ordinary],[np.flatnonzero(ordinary.target_valid[:,target])],scaler,target,device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start,cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        torch.manual_seed(seed+epoch)
        permutation = np.random.default_rng(seed+epoch).permutation(len(dataset))
        model.train()
        ratios, losses, weights = [], [], []
        device_order = torch.from_numpy(permutation).to(device)
        for offset in range(0,len(permutation),cfg["batch_size"]):
            batch = permutation[offset:offset+cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            x,y = training.batch(device_order[offset:offset+len(batch)])
            count = np.count_nonzero(batch>=training.real_count)
            for inputs,targets in zip(x.split(cfg["microbatch"]),y.split(cfg["microbatch"])):
                loss = F.mse_loss(model(inputs),targets,reduction="sum")/len(batch)
                loss.backward()
                losses.append(loss.detach())
                weights.append(len(batch))
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            ratios.append(count/len(batch))
        scalars = torch.stack(losses).cpu().tolist()
        if not all(map(math.isfinite,scalars)):
            raise FloatingPointError("Nonfinite TCN loss")
        loss_sum = sum(loss*weight for loss,weight in zip(scalars,weights))
        _,actual,pred = predict(model,ordinary,scaler,target,device,ordinary_prepared)
        score = float(np.mean(np.square((pred-actual)/scaler.scale[target])))
        if not math.isfinite(score):
            raise FloatingPointError("Invalid ordinary-Val MSE")
        scheduler.step(score)
        improved = score < best
        best,stale = (score,0) if improved else (best,stale+1)
        state = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                     epoch=epoch,best=best,stale=stale)
        if improved:
            save_checkpoint(best_path,state,binding)
        save_checkpoint(latest,state,binding)
        write_json(path/f"epoch_{epoch:03d}.json",dict(train_mse=loss_sum/len(dataset),ordinary_mse=score,
                   batch_synthetic_fraction=[float(x) for x in ratios],lr=optimizer.param_groups[0]["lr"]))
    winner = load_checkpoint(best_path,binding,device)
    model.load_state_dict(winner["model"])
    t,a,p = predict(model,ordinary,scaler,target,device,ordinary_prepared)
    ct,ca,cp = predict(model,cold,scaler,target,device)
    real = dataset.windows[0]
    use = real.index[real.target_valid[:,target]]
    syn_count = len(dataset)-len(use)
    real_cold = np.isin(real.times[use].astype("datetime64[D]"),binding["train_cold"]).sum()
    report = dict(binding=binding, checkpoint_sha256=digest(best_path),best_epoch=winner["epoch"],
        ordinary=dict(metrics(a,p),nmae=metrics(a,p)["mae"]/scaler.nmae[target]),
        cold=dict(metrics(ca,cp),nmae=float(np.abs(ca-cp).mean()/scaler.nmae[target]) if len(ca) else None),ordinary_persistence=persistence(ordinary,target),
        cold_persistence=persistence(cold,target),ordinary_daily_nmae=daily_errors(t,a,p,scaler.nmae[target]),
        cold_daily_nmae=daily_errors(ct,ca,cp,scaler.nmae[target]),
        support=dict(real=len(use),synthetic=syn_count,real_cold=int(real_cold),
                     synthetic_fraction=syn_count/len(dataset),
                     synthetic_to_real_cold=syn_count/int(real_cold) if real_cold else None,
                     real_slots=np.bincount(real.times[use].astype("int64")%1440//15,minlength=96).tolist(),
                     synthetic_slots=[syn_count//96]*96),
        seconds=time.perf_counter()-began,parameters=sum(q.numel() for q in model.parameters()),
        receptive_field=RECEPTIVE_FIELD,peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None)
    write_json(path/"report.json",report)
    write_json(path/"report.sha256.json",digest(path/"report.json"))
    return report


def main(args):
    scope = dict(partition_scope=config()["partition_scope"])
    if args.stage=="augment":
        length = freeze_selection(args.freeze,args.selection)
        generated = [args.generated_3407,args.generated_42]
        if any(p is None for p in generated):
            raise ValueError("Specify both approved generated directories")
        scope.update(length=length,selection_sha256=digest(args.selection),
                     generated_manifests=[digest(p/"samples.json") for p in generated],freeze_sha256=digest(args.freeze))
    authorize(args.approval,"FORECAST_"+args.stage.upper(),**scope)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda")
    dev = Development()
    args.run.mkdir(parents=True,exist_ok=True)
    scaler_path = args.run/"forecast_scaler.json"
    if scaler_path.exists():
        scaler = ForecastScaler(read_json(scaler_path))
        if (scaler.record["manifest_sha256"]!=dev.manifest_sha256
                or read_json(scaler_path.with_suffix(".sha256.json"))!=digest(scaler_path)):
            raise ValueError("Forecast scaler source differs")
        if args.stage=="augment" and read_json(args.selection)["scaler_sha256"]!=digest(scaler_path):
            raise ValueError("Forecast scaler differs from selection")
    elif args.stage=="augment":
        raise ValueError("Missing forecast scaler from selection")
    else:
        scaler = ForecastScaler.fit(dev.weather,dev.power,dev.split,dev.manifest_sha256)
        write_json(scaler_path,scaler.record)
        write_json(scaler_path.with_suffix(".sha256.json"),digest(scaler_path))
    cfg = config()["forecast"]
    results = {}
    comparisons = []
    arms = []
    lengths = L_VALUES if args.stage=="select" else (length,)
    support = {j:dev.windows(j,"Validation") for j in L_VALUES}
    reference = support[max(L_VALUES)]
    common_train = dev.windows(max(L_VALUES),"Train") if args.stage=="select" else None
    for length in lengths:
        real,ordinary,cold = dev.windows(length,"Train"),support[length],dev.windows(length,"Cold-Val")
        if common_train is not None:
            keep = np.isin(real.index,common_train.index)
            real.index,real.target_valid = real.index[keep],real.target_valid[keep]
        keep = np.isin(ordinary.index,reference.index)
        ordinary.index,ordinary.target_valid = ordinary.index[keep],ordinary.target_valid[keep]
        for seed in SEEDS:
            if args.stage=="augment":
                folder = generated[SEEDS.index(seed)]
                meta,x,y,_ = load_generated(folder,length)
                arm = verify_augmentation_arm(meta,seed,scope["selection_sha256"],scope["freeze_sha256"])
                if seed==SEEDS[0]:
                    generation_arm = arm
                elif generation_arm != arm:
                    raise ValueError("Use the same variant and guidance across paired seeds")
            cached_synth = scenarios(meta,x,y,length,4) if args.stage=="augment" else []
            multipliers = (0,) if args.stage=="select" else (0,1,2,4)
            for multiplier in multipliers:
                synth = cached_synth[:9*multiplier]
                for target,name in enumerate(TARGETS):
                    binding = dict(identity=identity(),seed=seed,stage=args.stage,component=name,length=length,
                        multiplier=multiplier,scaler_sha256=digest(scaler_path),manifest_sha256=dev.manifest_sha256,
                        generated_manifest_sha256=digest(folder/"samples.json") if multiplier else None,
                        generated_samples_sha256=meta["samples_sha256"] if multiplier else None,
                        selection_sha256=digest(args.selection) if args.stage=="augment" else None,
                        synthetic_ids=[w.source for w in synth],
                        train_cold=dev.days[(dev.split=="Train")&(dev.labels==1)].astype(str).tolist())
                    path = args.run/f"{args.stage}_L{length}_seed{seed}_{name}_{multiplier}x"
                    dataset = TrainingWindows(real,synth,target)
                    report = train_arm(path,binding,dataset,ordinary,cold,scaler,cfg,device,args.resume)
                    result_ref = dict(path=f"{path.name}/report.json",sha256=digest(path/"report.json"),
                                      checkpoint_sha256=report["checkpoint_sha256"],seed=seed,target=name,length=length)
                    arms.append(result_ref)
                    key = (length,seed,target)
                    if not multiplier:
                        results[key] = report
                    if args.stage=="augment":
                        deltas = {}
                        for group in ("ordinary","cold"):
                            deltas[group] = {m:(report[group][m]-results[key][group][m]
                                if report[group][m] is not None and results[key][group][m] is not None else None)
                                for m in ("mae","rmse","r2")}
                        comparisons.append(dict(result_ref,multiplier=multiplier,deltas=deltas))
    if args.stage=="select":
        write_json(args.run/"selection.json",dict(compare_lengths(results),identity=identity(),
                    scaler_sha256=digest(scaler_path),runs=arms))
    else:
        write_json(args.run/"augmentation_comparisons.json",dict(identity=identity(),scope=scope,runs=comparisons))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["select","augment"])
    for name in ("approval","run"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("selection","freeze","generated-3407","generated-42"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--resume",action="store_true")
    main(parser.parse_args())
