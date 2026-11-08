"""Separate reference comparisons and optional generated-only ECF diagnosis."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import cdist,pdist
from data import digest
from identity import identity, authorize, freeze_setup, read_json, write_json
from augmentation_adapter import load_generated
from pipeline_data import Development
from ecf_guidance import diagnose


def corr(a,b):
    a,b=np.ravel(a),np.ravel(b)
    return float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else None


def descriptors(v):
    ramps=np.diff(v,axis=1)
    return np.concatenate((v.mean(1),v.std(1),v.min(1),v.max(1),
                           np.quantile(v,.05,axis=1),np.quantile(v,.95,axis=1),
                           np.abs(ramps).mean(1),np.abs(ramps).max(1)),axis=1)


def compare(s,r):
    fs,fr=descriptors(s),descriptors(r)
    scale=fr.std(0)
    scale=np.where(scale>0,scale,1)
    a,b=(fs-fr.mean(0))/scale,(fr-fr.mean(0))/scale
    pair=pdist(b)
    bandwidth=np.median(pair[pair>0]) if (pair>0).any() else 1.
    kernel=lambda x,y:np.exp(-cdist(x,y,"sqeuclidean")/(2*bandwidth**2))
    return dict(mean=s.mean((0,1)).tolist(),std=s.std((0,1)).tolist(),
                reference_mean=r.mean((0,1)).tolist(),reference_std=r.std((0,1)).tolist(),
                quantiles=np.quantile(s,[.01,.05,.5,.95,.99],axis=(0,1)).tolist(),
                reference_quantiles=np.quantile(r,[.01,.05,.5,.95,.99],axis=(0,1)).tolist(),
                wasserstein=[wasserstein_distance(s[...,i].ravel(),r[...,i].ravel()) for i in range(s.shape[-1])],
                mmd2=float(kernel(a,a).mean()+kernel(b,b).mean()-2*kernel(a,b).mean()),
                reference_bandwidth=float(bandwidth),
                autocorrelation_lag1=[corr(s[:,:-1,i],s[:,1:,i]) for i in range(s.shape[-1])],
                ramp_abs_mean=np.abs(np.diff(s,axis=1)).mean((0,1)).tolist(),
                ramp_abs_max=np.abs(np.diff(s,axis=1)).max((0,1)).tolist(),
                peak_slot=np.argmax(s,axis=1).tolist(),intraday_mean=s.mean(0).tolist(),
                intraday_std=s.std(0).tolist(),descriptor_pair_distance=pdist(a).tolist(),
                nearest_reference_descriptor_distance=cdist(a,b).min(1).tolist())


def relations(x,y):
    hourly=y.reshape(len(y),24,4,3).mean(2)
    return dict(power_pair_order=["wind-pv","wind-load","pv-load"],
        contemporaneous=[corr(y[...,a],y[...,b]) for a,b in [(0,1),(0,2),(1,2)]],
        lag_one_quarter=[corr(y[:,:-1,a],y[:,1:,b]) for a,b in [(0,1),(0,2),(1,2)]],
        lag_one_quarter_reverse=[corr(y[:,:-1,b],y[:,1:,a]) for a,b in [(0,1),(0,2),(1,2)]],
        hourly_weather_power=[[corr(x[...,a],hourly[...,b]) for b in range(3)] for a in range(8)],
        hourly_weather_pair=[[corr(x[...,a],x[...,b]) for b in range(8)] for a in range(8)],
        hourly_weather_power_ramp=[[corr(np.diff(x[...,a],axis=1),np.diff(hourly[...,b],axis=1))
                                     for b in range(3)] for a in range(8)])


def evaluate(x,y,rx,ry):
    for a,n,c in ((x,24,8),(rx,24,8),(y,96,3),(ry,96,3)):
        if a.ndim!=3 or a.shape[1:]!=(n,c) or not len(a) or not np.isfinite(a).all():
            raise ValueError("Complete finite day arrays required")
    if len(x)!=len(y) or len(rx)!=len(ry):
        raise ValueError("Unpaired days")
    lo=np.array([-90,0,0,0,0,-1,-1,0]);hi=np.array([60,100,np.inf,np.inf,np.inf,1,1,np.inf])
    # Clock proxy. Actual astronomical night requires site metadata.
    night=np.r_[0:24,80:96]
    flat=np.concatenate((x.reshape(len(x),-1),y.reshape(len(y),-1)),1)
    real=np.concatenate((rx.reshape(len(rx),-1),ry.reshape(len(ry),-1)),1)
    scale=real.std(0)
    scale=np.where(scale>0,scale,1)
    wind_angle = np.arctan2(x[...,5],x[...,6])
    ref_angle = np.arctan2(rx[...,5],rx[...,6])
    def circular(angle):
        z = np.exp(1j*angle).mean()
        return dict(mean_degrees=float(np.rad2deg(np.angle(z))%360),resultant_length=float(abs(z)))
    return dict(wind_direction=circular(wind_angle),reference_wind_direction=circular(ref_angle),
                weather=compare(x,rx),power=compare(y,ry),relationships=relations(x,y),
                reference_relationships=relations(rx,ry),
                wind_negative_fraction=float((y[...,0]<0).mean()),
                pv_negative_fraction=float((y[...,1]<0).mean()),
                pv_clock_night_abs_mean=float(np.abs(y[:,night,1]).mean()),
                pv_clock_night_reference_abs_mean=float(np.abs(ry[:,night,1]).mean()),
                pv_intraday_mean=y[...,1].mean(0).tolist(),
                load_outside_reference_fraction=float(((y[...,2]<ry[...,2].min())|(y[...,2]>ry[...,2].max())).mean()),
                weather_range_violation=((x<lo)|(x>hi)).mean((0,1)).tolist(),
                wind_direction_unit_radius_error=float(np.abs(np.linalg.norm(x[...,5:7],axis=-1)-1).mean()),
                duplicate_fraction=1-len(np.unique(flat,axis=0))/len(flat),
                pairwise_reference_scaled_distance=pdist(flat/scale).tolist(),
                nearest_reference_distance=cdist(flat/scale,real/scale).min(1).tolist())


def quality(x,y,refs,threshold,forward=None):
    x,y = x[:,-24:],y[:,-96:]
    if forward is not None and (len(forward)!=len(x) or
            not np.array_equal(np.asarray(forward)[:,0],x[:,:,0],equal_nan=True)):
        raise ValueError("Forward diagnostic does not match the generated target-day temperature")
    diagnostics = [diagnose(None if forward is None else forward[i],threshold) for i in range(len(x))]
    valid = sum(r["label_valid"] for r in diagnostics)
    cold = sum(r["cold_label"]==1 for r in diagnostics)
    return dict(references={name:evaluate(x,y,*ref) for name,ref in refs.items()},
                ecf=dict(total=len(x),valid=valid,cold=cold,ratio=cold/valid if valid else None,
                         full_strength_valid=sum(r["ecf_value_valid"] for r in diagnostics),rows=diagnostics))


def paired(base, x0,y0, arm, x,y, across_variants=False):
    ids = lambda meta: [r["paired_id"] for r in meta["records"]]
    if across_variants:
        good=(base["variant"]=="M0" and arm["variant"]=="M1" and base["strength"]==arm["strength"])
        a,b=(m["artifacts"]["artifacts"] for m in (base,arm))
        good=good and all(a[k]==b[k] for k in ("classifier.best.pt","diffusion_scaler.json","diffusion_samples.json"))
    else:
        good=(base["strength"]==0 and base["variant"]==arm["variant"] and
              base["artifacts"]["artifacts"]==arm["artifacts"]["artifacts"])
    if not good or base["initial_noise_sha256"]!=arm["initial_noise_sha256"] or ids(base)!=ids(arm) or any(base[k]!=arm[k] for k in ("seed","length","identity")):
        raise ValueError("Unmatched paired generation comparison")
    x0,y0,x,y = x0[:,-24:],y0[:,-96:],x[:,-24:],y[:,-96:]
    a,b = relations(x0,y0),relations(x,y)
    return dict(paired_ids=ids(arm),probability_delta=[r["probability"]-s["probability"]
                for s,r in zip(base["records"],arm["records"])],
                daily_temperature_mean_delta=(x[...,0]-x0[...,0]).mean(1).tolist(),
                power_mean_delta=(y-y0).mean(1).tolist(),
                power_ramp_abs_mean_delta=(np.abs(np.diff(y,axis=1)).mean(1)-
                                           np.abs(np.diff(y0,axis=1)).mean(1)).tolist(),
                correlations_lambda0=a,correlations_guided=b,
                power_descriptor_pair_distance_lambda0=pdist(descriptors(y0)).tolist(),
                power_descriptor_pair_distance_guided=pdist(descriptors(y)).tolist(),
                ecf_rate_delta=None)


def main(args):
    length=freeze_setup(args.freeze)
    keys=[(v,s,g) for v in ("M0","M1") for s in (3407,42) for g in (0,5,10)]
    paths=[args.generated_root/f"{v}-{s}-g{g}" for v,s,g in keys]
    freeze_hash=digest(args.freeze)
    authorize(args.approval,"QUALITY",freeze_sha256=freeze_hash,
              generated_manifests=[digest(p/"samples.json") for p in paths])
    evaluate_grid(args.out,keys,paths,length,freeze_hash)


def evaluate_grid(out,keys,paths,length,freeze_hash,dev=None,chain=None):
    dev=Development() if dev is None else dev
    refs = {}
    for name in ("Train","Cold-Val"):
        use = (dev.split==name)&(dev.labels==1)
        if use.sum() != (9 if name=="Train" else 3):
            raise ValueError("Reference count mismatch")
        refs[name] = dev.weather[use],dev.power[use]
    artifacts,result={},{}
    for (variant,seed,strength),path in zip(keys,paths):
        meta,x,y,trace = load_generated(path,length)
        if ((meta["mode"],meta["variant"],meta["seed"],meta["strength"])!=("formal",variant,seed,strength)
                or meta["artifacts"]["freeze_sha256"]!=freeze_hash):
            raise ValueError("Invalid generation arm")
        with np.load(path/"samples.npz",allow_pickle=False) as contents:
            report = {form:quality(contents[f"x_{form}"],contents[f"y_{form}"],refs,dev.threshold)
                      for form in ("raw","clipped")}
        report.update(records=meta["records"],generated_manifest_sha256=digest(path/"samples.json"),
                      gradient_peak_norm=trace[:,:,6:10].max((0,1)).tolist(),
                      gradient_mean_norm=trace[:,:,6:10].mean((0,1)).tolist(),
                      mean_final_probability=float(np.mean([r["probability"] for r in meta["records"]])))
        if strength:
            report["paired_to_lambda0"]=paired(*artifacts[variant,seed,0],meta,x,y)
        if variant=="M1":
            report["paired_to_M0"]=paired(*artifacts["M0",seed,strength],meta,x,y,across_variants=True)
        artifacts[variant,seed,strength]=(meta,x,y)
        result[f"{variant}-{seed}-g{strength}"]=report
    stability={}
    for variant in ("M0","M1"):
        for strength in (0,5,10):
            a,b=[result[f"{variant}-{seed}-g{strength}"] for seed in (3407,42)]
            stability[f"{variant}-g{strength}"]=dict(
                final_probability_delta=b["mean_final_probability"]-a["mean_final_probability"],
                reference_power_mmd2_delta={key:b["raw"]["references"][key]["power"]["mmd2"]-
                    a["raw"]["references"][key]["power"]["mmd2"] for key in refs})
    if out.exists():
        raise FileExistsError(out)
    report=dict(identity=identity(),references=dev.manifest_sha256,arms=result,seed_stability=stability)
    if chain is not None:
        report["abc_chain"]=chain
    write_json(out,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("generated-root","freeze","approval","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
