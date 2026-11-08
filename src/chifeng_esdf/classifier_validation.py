"""Train-only grouped validation of the noisy classifier."""
from datetime import date
import numpy as np
import torch
from torch.nn import functional as F
from classifier import Classifier
from data import fit_scaler, normalize
from identity import load_checkpoint, save_checkpoint, write_json
from sde import VE, shared_noisy_epoch


def internal_folds(plan):
    train = {date.fromisoformat(r["date"]).toordinal():i for i,r in enumerate(plan)
             if r["analysis_split"]=="Train" and r["label"] in (0,1)}
    positives = sorted(d for d,i in train.items() if plan[i]["label"]==1)
    groups=[]
    for day in positives:
        if not groups or day-groups[-1][-1]>3:
            groups.append([])
        groups[-1].append(day)
    if len(groups)<2:
        raise ValueError("Need at least two separated ECF support groups")
    folds=[]
    for group in groups:
        val = {d for d,i in train.items() if d in group or
               (plan[i]["label"]==0 and group[0]-3<=d<=group[-1]+3)}
        blocked={d+k for d in val for k in range(-3,4)}
        fit = sorted(d for d in train if d not in blocked)
        if any(not any(plan[train[d]]["label"]==c for d in dates)
               for dates in (fit,val) for c in (0,1)):
            raise ValueError("Each internal split needs both classes")
        folds.append(dict(train=[train[d] for d in fit],validation=[train[d] for d in sorted(val)],
                          positive_days=[date.fromordinal(d).isoformat() for d in group]))
    return folds


def fold_arrays(dev, x, y, indices):
    # Fit using only values appearing in fold-fit inputs (not held-out dates).
    fit_days=set(dev.days[indices])
    fit_days.update(dev.days[indices]-np.timedelta64(1,"D"))
    split=np.where(np.isin(dev.days,list(fit_days)) & (dev.split=="Train"),"Train","Excluded")
    xm,xs=fit_scaler(dev.weather,split,weather=True)
    ym,ys=fit_scaler(dev.power,split)
    xn,mx=normalize(x,xm,xs)
    yn,my=normalize(y,ym,ys)
    return (xn,yn,mx,my),dict(fit_dates=dev.days[split=="Train"].astype(str).tolist(),
                              x_min=xm.tolist(),x_range=xs.tolist(),y_min=ym.tolist(),y_range=ys.tolist())


def evaluate(model,schedule,clean,masks,labels,steps,repeats,seed):
    rng=torch.Generator(device=labels.device).manual_seed(seed)
    rows=[]
    with torch.no_grad():
        for step in steps:
            logits=[]
            for _ in range(repeats):
                idx=torch.full_like(labels,step,dtype=torch.long)
                noisy,_=schedule.noise(clean,idx,rng,masks)
                logits.append(model(*noisy,schedule.time(idx),masks)-model.log_prior_shift)
            z=torch.stack(logits)
            p=z.sigmoid()
            error=F.binary_cross_entropy_with_logits(z,labels.expand_as(z),reduction="none")
            pos,neg=labels==1,labels==0
            rows.append(dict(step=step,positive_bce=error[:,pos].mean().item(),
                             negative_bce=error[:,neg].mean().item(),
                             sensitivity=(p[:,pos]>=.5).float().mean().item(),
                             specificity=(p[:,neg]<.5).float().mean().item()))
    return rows


def fit_fold(arrays, labels, fit, val, cfg, candidates, device, path, binding, resume):
    x,y,mx,my=[torch.as_tensor(a,device=device) for a in arrays]
    labels=torch.as_tensor(labels,dtype=torch.float32,device=device)
    fit,val=[torch.as_tensor(a,dtype=torch.long,device=device) for a in (fit,val)]
    torch.manual_seed(cfg["seed"])
    model=Classifier().to(device)
    schedule=VE().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"])
    n=(labels[fit]==1).sum()
    weight=(len(fit)-n)/n
    model.log_prior_shift.copy_(weight.log())
    start,records=0,[]
    if path.exists():
        if not resume:
            raise ValueError("Existing classifier fold requires --resume")
        saved=load_checkpoint(path,binding,device)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start,records=saved["epoch"],saved["records"]
    for epoch in range(start,max(candidates)):
        ids,t,z,_,m=shared_noisy_epoch(schedule,(x,y),(mx,my),fit,cfg["seed"],epoch)
        for batch in torch.arange(len(ids),device=device).split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(model(z[0][batch],z[1][batch],t[batch],
                                                         (m[0][batch],m[1][batch])),labels[ids[batch]],pos_weight=weight)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite fold loss")
            loss.backward()
            if not all(p.grad.isfinite().all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite fold gradient")
            opt.step()
        if epoch+1 in candidates:
            levels=evaluate(model,schedule,(x[val],y[val]),(mx[val],my[val]),labels[val],
                            cfg["validation_steps"],cfg["validation_repeats_per_step"],cfg["seed"])
            score=float(np.mean([(r["positive_bce"]+r["negative_bce"])/2 for r in levels]))
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite fold validation score")
            records.append(dict(epoch=epoch+1,score=score,noise_levels=levels))
        save_checkpoint(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,records=records),binding)
    return records


def select_epochs(dev,cfg,run,binding,resume,device="cuda"):
    folds=internal_folds(dev.plan)
    x,y=dev.diffusion_context(cfg["length"])
    candidates=cfg["classifier_epoch_candidates"]
    results=[]
    for i,fold in enumerate(folds):
        fit,val=fold["train"],fold["validation"]
        arrays,scaler=fold_arrays(dev,x,y,fit)
        fold_binding=dict(binding,fold=i,scaler=scaler,fit=fit,validation=val)
        records=fit_fold(arrays,dev.labels,fit,val,cfg,candidates,device,
                         run/f"classifier.fold{i}.latest.pt",fold_binding,resume)
        results.append(dict(positive_days=fold["positive_days"],fit=[dev.plan[k]["date"] for k in fit],
                            validation=[dev.plan[k]["date"] for k in val],scaler=scaler,records=records))
    scores={e:float(np.mean([next(r["score"] for r in f["records"] if r["epoch"]==e) for f in results]))
            for e in candidates}
    selected=min(candidates,key=lambda e:(scores[e],e))
    report=dict(binding=binding,selected_epochs=selected,scores=scores,folds=results)
    write_json(run/"classifier_internal_validation.json",report)
    return selected
