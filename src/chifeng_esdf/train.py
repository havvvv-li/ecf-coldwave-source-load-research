"""Formal training entry. Requires separately frozen approval bound to artifacts."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import config, digest
from identity import finite_gradients, authorize, identity, freeze_setup, load_checkpoint, save_checkpoint, read_json, write_json
from pipeline_data import Development
from model import VE, JointDenoiser, Classifier, score_loss
from sde import shared_noisy_epoch
from classifier_validation import select_epochs
import time


def checkpoint_binding(cfg, name, scaler_path, freeze_path):
    run=scaler_path.parent
    binding=dict(identity=identity(),seed=cfg["seed"],length=cfg["length"],component=name,
                 scaler_sha256=digest(scaler_path),freeze_sha256=digest(freeze_path),
                 sample_manifest_sha256=digest(run/"diffusion_samples.json"))
    if name=="classifier":
        binding["internal_validation_sha256"]=digest(run/"classifier_internal_validation.json")
    return binding


def run_model(args, cfg, arrays, run, dev, scaler_path):
    device = torch.device("cuda")
    torch.manual_seed(cfg["seed"])
    model = (Classifier() if args.component == "classifier" else JointDenoiser(args.variant)).to(device)
    schedule = VE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    split = arrays["split"]
    labels = torch.as_tensor(arrays["labels"], dtype=torch.float32, device=device)
    valid = arrays["labels"] >= 0
    train = split == "Train"
    if args.component == "classifier":
        train = train & valid
        positive = int((arrays["labels"][train] == 1).sum())
        if positive != 9 or train.sum()-positive != 252:
            raise ValueError("Unexpected classifier counts")
        weight = torch.tensor((train.sum()-positive)/positive, device=device, dtype=torch.float32)
        if weight.item()!=cfg["classifier_pos_weight_candidate"]:
            raise ValueError("Candidate class weight differs")
        model.log_prior_shift.copy_(weight.log())
    train_ids = torch.as_tensor(np.flatnonzero(split=="Train"),device=device)
    val_ids = torch.as_tensor(np.flatnonzero(split=="Validation"),device=device)
    x, y, mx, my = [torch.as_tensor(arrays[k], device=device) for k in ("x", "y", "mx", "my")]

    def batch_loss(ids, state, eps, masks, t, fixed_step=None):
        if args.component == "denoiser":
            return score_loss(model(*state,t,masks),eps,masks,t,per_day=fixed_step is not None)
        logits = model(*state, t, masks)
        if fixed_step is not None:
            logits = logits-model.log_prior_shift
            return F.binary_cross_entropy_with_logits(logits,labels[ids].clamp_min(0),reduction="none"),logits.sigmoid()
        return F.binary_cross_entropy_with_logits(logits, labels[ids], pos_weight=weight)

    def validate():
        known = val_ids[labels[val_ids]>=0]
        ids = val_ids if args.component=="denoiser" else known
        rng = torch.Generator(device=device).manual_seed(cfg["seed"])
        losses, probs = [], []
        for step in cfg["validation_steps"]*cfg["validation_repeats_per_step"]:
            index = torch.full((len(val_ids),),step,device=device)
            masks = mx[val_ids],my[val_ids]
            state,eps = schedule.noise((x[val_ids],y[val_ids]),index,rng,masks)
            use = labels[val_ids]>=0 if args.component=="classifier" else torch.ones_like(index,dtype=torch.bool)
            state,eps,masks = (tuple(a[use] for a in pair) for pair in (state,eps,masks))
            out = batch_loss(ids,state,eps,masks,schedule.time(index[use]),step)
            if args.component=="classifier":
                loss,prob = out
                probs.append(prob)
            else:
                loss = out
            losses.append(loss)
        avg = torch.stack(losses).mean(0)
        if not len(avg) or not avg.isfinite().all():
            raise ValueError("Ordinary-Val score unavailable")
        plan = dev.plan
        days = {plan[i]["date"]:{"loss":v,"label":plan[i]["label"]} for i,v in zip(ids.tolist(),avg.tolist())}
        report = dict(selection_split="Ordinary Val",days=days)
        if probs:
            p = torch.stack(probs).mean(0)
            for day,value in zip(days,p.tolist()):
                days[day]["probability"] = value
        return avg.mean().item(),report


    name = args.variant if args.component == "denoiser" else "classifier"
    latest = run/f"{name}.latest.pt"
    binding = checkpoint_binding(cfg,name,scaler_path,args.freeze)
    start, best, stale = 0, math.inf, 0
    best_path=run/f"{name}.best.pt"
    for path in (latest,best_path):
        if path.exists()!=path.with_suffix(".sha256.json").exists() or path.with_suffix(".tmp").exists():
            raise ValueError("Incomplete model checkpoint")
    if best_path.exists() and not latest.exists():
        raise ValueError("Latest checkpoint missing")
    if best_path.exists():
        load_checkpoint(best_path,binding,"cpu")
    if latest.exists():
        state = load_checkpoint(latest,binding,device)
        if state["epoch"]+1>=cfg["epochs"] or state["stale"]>=cfg["patience"]:
            load_checkpoint(run/f"{name}.best.pt",binding,device)
            return
        if not args.resume:
            raise ValueError("Checkpoint exists")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, stale = state["epoch"]+1, state["best"], state["stale"]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if stale >= cfg["patience"]:
        return
    for epoch in range(start, cfg["epochs"]):
        ids,t,state,eps,masks = shared_noisy_epoch(schedule,(x,y),(mx,my),train_ids,cfg["seed"],epoch)
        positions = torch.arange(len(ids),device=device)
        if args.component=="classifier":
            positions = positions[labels[ids]>=0]
        model.train()
        total = 0.
        for batch in positions.split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            noisy,noise,observed = (tuple(a[batch] for a in pair) for pair in (state,eps,masks))
            loss = batch_loss(ids[batch],noisy,noise,observed,t[batch])
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            if not finite_gradients(model):
                raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            total += loss.item()*len(batch)
        if args.component=="classifier":
            validation,details=None,dict(selection_split="Train grouped internal folds",refit_epochs=cfg["epochs"])
            improved=epoch+1==cfg["epochs"]
            best,stale=0.,0
        else:
            model.eval()
            with torch.no_grad():
                validation,details=validate()
            if not math.isfinite(validation):
                raise FloatingPointError("Nonfinite validation loss")
            improved=validation<best
            best,stale=(validation,0) if improved else (best,stale+1)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                     best=best, stale=stale)
        if improved:
            save_checkpoint(run/f"{name}.best.pt",state,binding)
        save_checkpoint(latest,state,binding)
        write_json(run/f"{name}.{epoch:03d}.json",dict(epoch=epoch,train=total/len(positions),
                   validation=validation,details=details,seconds=time.perf_counter()-started,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        if stale >= cfg["patience"]:
            break


def execute(args,length,dev=None,prepared=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.run.mkdir(parents=True,exist_ok=True)
    cfg = dict(config(),seed=args.seed,length=length)
    import msvcrt
    with (args.run/".execution.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        dev = Development() if dev is None else dev
        scaler_path = args.run/"diffusion_scaler.json"
        existing = None
        if scaler_path.exists():
            if read_json(scaler_path.with_suffix(".sha256.json"))!=digest(scaler_path):
                raise ValueError("Diffusion scaler digest mismatch")
            existing = read_json(scaler_path)
        elif args.resume and any(args.run.glob("*.pt")):
            raise ValueError("Missing resume scaler")
        if prepared is not None and length in prepared:
            arrays,scaler=prepared[length]
            if existing is not None and existing!=scaler:
                raise ValueError("Seed scaler differs from cached Train scaler")
        else:
            arrays,scaler=dev.diffusion(length,existing)
            if prepared is not None:
                prepared[length]=(arrays,scaler)
        if existing is None:
            write_json(scaler_path,scaler)
            write_json(scaler_path.with_suffix(".sha256.json"),digest(scaler_path))
        sample_manifest = args.run/"diffusion_samples.json"
        sample_record = dev.diffusion_manifest(length)
        if sample_manifest.exists() and read_json(sample_manifest)!=sample_record:
            raise ValueError("Diffusion sample manifest differs")
        if not sample_manifest.exists():
            write_json(sample_manifest,sample_record)
        if args.component=="classifier":
            cv_binding=checkpoint_binding(cfg,"classifier-validation",scaler_path,args.freeze)
            cv_path=args.run/"classifier_internal_validation.json"
            if cv_path.exists():
                cv=read_json(cv_path)
                if cv["binding"]!=cv_binding or read_json(cv_path.with_suffix(".sha256.json"))!=digest(cv_path):
                    raise ValueError("Internal validation identity differs")
                epochs=cv["selected_epochs"]
            else:
                epochs=select_epochs(dev,cfg,args.run,cv_binding,args.resume)
                write_json(cv_path.with_suffix(".sha256.json"),digest(cv_path))
            if epochs not in cfg["classifier_epoch_candidates"]:
                raise ValueError("Invalid classifier refit horizon")
            cfg=dict(cfg,epochs=epochs)
        run_model(args,cfg,arrays,args.run,dev,scaler_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--approval", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--component", choices=["denoiser", "classifier"], required=True)
    parser.add_argument("--variant", choices=["M0", "M1"], default="M0")
    parser.add_argument("--resume", action="store_true")
    for key in ("freeze",):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--seed",type=int,choices=config()["seeds"],required=True)
    args = parser.parse_args()
    length = freeze_setup(args.freeze)
    authorize(args.approval,"DIFFUSION_TRAINING",length=length,freeze_sha256=digest(args.freeze),
              seeds=config()["seeds"],components=["M0","M1","classifier"])
    execute(args,length)
