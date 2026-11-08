"""Gated joint sample generation with paired scenario identities."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from data import config, digest, HERE, inverse
from identity import authorize, freeze_setup, identity, load_checkpoint, read_json, write_json
from model import VE, JointDenoiser, Classifier, sample, cold_logit
from train import checkpoint_binding
from augmentation_adapter import load_generated
from weather_alignment import grids


def restore(state,scaler):
    raw,clipped,rates = [],[],[]
    for name,z in zip(("x","y"),state):
        z = z.detach().cpu().numpy() if torch.is_tensor(z) else np.asarray(z)
        lo = np.asarray(scaler[f"{name}_min"])
        span = np.asarray(scaler[f"{name}_range"])
        if not np.isfinite(z).all() or not np.isfinite(lo).all() or not (span>0).all():
            raise ValueError("Invalid generated values or scaler")
        crop = z.clip(0,1)
        if name=="x":
            pair = 2*z[...,5:7]-1
            # A common radial contraction preserves the wind-direction angle.
            radius = np.linalg.norm(pair,axis=-1,keepdims=True)
            crop[...,5:7] = np.where(radius>1,(pair/np.maximum(1,radius)+1)/2,z[...,5:7])
        raw.append(inverse(z,lo,span))
        clipped.append(inverse(crop,lo,span))
        rates.append((crop!=z).mean((1,2)))
    return raw,clipped,rates


def write_outputs(out, state, scaler, metadata, probabilities, traces, initial_states):
    raw,clipped,rates = restore(state,scaler)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"samples.npz",x_raw=raw[0],y_raw=raw[1],
                        x_clipped=clipped[0],y_clipped=clipped[1],pc_trace=np.stack(traces),
                        x_target_raw=raw[0][:,-24:],y_target_raw=raw[1][:,-96:],
                        x_target_clipped=clipped[0][:,-24:],y_target_clipped=clipped[1][:,-96:],
                        x_initial=np.concatenate(initial_states[0]),y_initial=np.concatenate(initial_states[1]))
    for i,row in enumerate(metadata["records"]):
        row.update(probability=float(probabilities[i]),x_clip_fraction=float(rates[0][i]),
                   y_clip_fraction=float(rates[1][i]))
    metadata["samples_sha256"] = digest(out/"samples.npz")
    write_json(out/"samples.json",metadata)
    write_json(out/"samples.sha256.json",digest(out/"samples.json"))


def generate(model,classifier,scaler,device,length,seed,strength,variant,calendar_days,artifacts,mode,out):
    pt,wt = grids(calendar_days[0],length)
    schedule = VE().to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    weather,power,probs,records,traces = [],[],[],[],[]
    initial=[]
    initial_states=([],[])
    def record_initial(state):
        h=hashlib.sha256()
        for z,blocks in zip(state,initial_states):
            array=z.detach().cpu().numpy().copy()
            blocks.append(array)
            h.update(array.tobytes())
        initial.append(h.hexdigest())
    for start in range(0,36,9):
        state,trace = sample(model,classifier,schedule,9,seed,strength,trace=True,
                             shapes=((len(wt),8),(len(pt),3)),generator=rng,initial_observer=record_initial)
        traces.append(trace.cpu().numpy())
        weather.append(state[0].cpu())
        power.append(state[1].cpu())
        with torch.no_grad():
            probs.extend(cold_logit(classifier,state).sigmoid().cpu().tolist())
        for index in range(start,start+9):
            records.append(dict(id=f"{mode}-L{length}-{variant}-{seed}-g{strength}-{index:02d}",
                paired_id=f"L{length}-{seed}-{index:02d}",order=index,seed=seed,batch_index=start//9,
                calendar_day=calendar_days[index%len(calendar_days)],
                target_day=calendar_days[index%len(calendar_days)],
                ecf_label_source="B2 T05-Train classifier condition" if strength else None,
                ecf_math_confirmed=None,
                category="ECF_cold_guided" if strength else "unconditional"))
    metadata = dict(identity=identity(),seed=seed,length=length,strength=strength,variant=variant,
                    mode=mode,artifacts=artifacts,records=records,initial_noise_sha256=initial,
                    ecf_forward_temperature_support=False)
    write_outputs(out,(torch.cat(weather),torch.cat(power)),scaler,metadata,probs,traces,initial_states)


def generation_files(run,variant):
    return [run/f"{variant}.best.pt",run/"classifier.best.pt",run/"diffusion_scaler.json"]


def generation_scope(run,variant,seed,strength,length,freeze):
    files=generation_files(run,variant)
    hashes = {p.name:digest(p) for p in [*files,run/"diffusion_samples.json",
              run/"classifier_internal_validation.json"]}
    return dict(artifacts=hashes,length=length,seed=seed,strength=strength,variant=variant,
                count=36,freeze_sha256=digest(freeze))


def load_models(run,variant,seed,length,freeze):
    files=generation_files(run,variant)
    device = "cuda"
    cfg = dict(config(),seed=seed,length=length)
    denoiser,classifier = JointDenoiser(variant).to(device),Classifier().to(device)
    for net,name,path in zip((denoiser,classifier),(variant,"classifier"),files):
        binding = checkpoint_binding(cfg,name,files[2],freeze)
        net.load_state_dict(load_checkpoint(path,binding,device)["model"])
    if read_json(files[2].with_suffix(".sha256.json"))!=digest(files[2]):
        raise ValueError("Diffusion scaler digest mismatch")
    scaler = read_json(files[2])
    if scaler["fit_scope"]!="real_Train_only" or scaler["manifest_sha256"]!=digest(HERE/"DATA_MANIFEST.json"):
        raise ValueError("Scaler source mismatch")
    days = [r["date"] for r in read_json(HERE/"DATA_MANIFEST.json") if r["analysis_split"]=="Train" and r["label"]==1]
    return denoiser,classifier,scaler,days


def main(args):
    length=freeze_setup(args.freeze)
    scope=generation_scope(args.run,args.variant,args.seed,args.strength,length,args.freeze)
    authorize(args.approval,"GENERATION",**scope)
    if args.out.exists():
        meta,_,_,_ = load_generated(args.out,length)
        if meta["mode"]!="formal" or meta["artifacts"]!=scope:
            raise ValueError("Existing generation identity differs")
        return
    denoiser,classifier,scaler,days=load_models(args.run,args.variant,args.seed,length,args.freeze)
    generate(denoiser,classifier,scaler,"cuda",length,args.seed,args.strength,args.variant,days,scope,"formal",args.out)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("approval","run","freeze","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--variant",choices=["M0","M1"],required=True)
    parser.add_argument("--strength",type=int,choices=config()["guidance"],required=True)
    parser.add_argument("--seed",type=int,choices=config()["seeds"],required=True)
    main(parser.parse_args())
