"""Separate raw/clipped metrics, with days equally weighted in paired comparisons."""
import numpy as np

def corr(a,b):
    if min(a.std(),b.std()) == 0:
        return None
    return float(np.corrcoef(a,b)[0,1])

def dependence(z,w):
    hourly = z.reshape(-1,24,4,3).mean(2)
    weather = w.reshape(-1,24,8)
    result = {}
    for label,i,j in [(f"weather_{i}_power_{j}",i,j) for i in range(8) for j in range(3)]:
        result[label] = {str(lag):corr(weather[:,:24-lag,i].ravel(),hourly[:,lag:,j].ravel())
                         for lag in (0,1,3)}
        edges = np.unique(np.quantile(weather[...,i],[0,.25,.5,.75,1]))
        result[label+"_conditional_bins"] = [
            [float(lo),float(hi),int(m.sum()),float(hourly[...,j][m].mean()) if m.any() else None]
            for k,(lo,hi) in enumerate(zip(edges[:-1],edges[1:]))
            for m in [(weather[...,i]>=lo)&((weather[...,i]<=hi) if k==len(edges)-2 else (weather[...,i]<hi))]]
    result["power_correlations"] = [corr(z[...,i].ravel(),z[...,j].ravel()) for i,j in ((0,1),(0,2),(1,2))]
    result["power_lag_correlations"] = {f"{i}_{j}":[corr(z[..., :-lag,i].ravel(),z[..., lag:,j].ravel()) for lag in (1,4,24)] for i in range(3) for j in range(3) if i!=j}
    energy = z.sum(axis=-2)
    result["energy_correlations"] = [corr(energy[...,i].ravel(),energy[...,j].ravel()) for i,j in ((0,1),(0,2),(1,2))]
    return result

def evaluate(raw,clipped,true,weather,train,lo,span):
    def metrics(z):
        night = np.repeat(weather[...,7]<=1.,4,axis=1)
        negative = (z<0).mean(axis=(0,1,2))
        outside = ((z<lo)|(z>lo+span)).mean(axis=(0,1,2))
        quantile = lambda x: np.quantile(x,[0,.01,.05,.5,.95,.99,1],axis=0).tolist()
        result = {"negative":negative.tolist(),"outside_train_minmax":outside.tolist(),
                  "nonfinite":int((~np.isfinite(z)).sum()),
                  "quantiles":quantile(z.reshape(-1,3)), "diurnal":z.mean((0,1)).tolist(),
                  "ramp_quantiles":quantile(np.diff(z,axis=2).reshape(-1,3)),
                  "daily_sum_times_quarter_hour":quantile((z.sum(2)*.25).reshape(-1,3)),
                  "night_pv_abs_mean":float(np.broadcast_to(night[:,None,:],z.shape[:3]).sum() and
                    np.abs(z[...,1])[np.broadcast_to(night[:,None,:],z.shape[:3])].mean()),
                  "autocorrelation_lag_1_4_24":[[corr(z[:,:,:-lag,j].ravel(),z[:,:,lag:,j].ravel())
                                             for j in range(3)] for lag in (1,4,24)],
                  "dependence":dependence(z,np.repeat(weather,4,axis=0))}
        result["mean"] = z.mean((0,1,2)).tolist()
        result["std"] = z.std((0,1,2)).tolist()
        result["nonfinite_fraction"] = result["nonfinite"]/z.size
        result["duplicate_fraction"] = 1-len(np.unique(z.reshape(-1,288),axis=0))/(z.shape[0]*z.shape[1])
        result["daily_peak_to_trough"] = quantile(np.ptp(z,axis=2).reshape(-1,3))
        # Sliced Wasserstein on simultaneous normalized triples.
        g = np.random.default_rng(3407)
        directions = g.normal(size=(3,32))
        directions /= np.linalg.norm(directions,axis=0)
        a = (z.reshape(-1,3)/span) @ directions
        b = (np.repeat(true.reshape(-1,3),4,axis=0)/span) @ directions
        result["joint_sliced_w1"] = float(np.abs(np.sort(a,axis=0)-np.sort(b,axis=0)).mean())
        sort = np.sort(z.reshape(-1,3),axis=0)
        ref = np.sort(np.repeat(true.reshape(-1,3),4,axis=0),axis=0)
        result["pooled_w1"] = np.abs(sort-ref).mean(0).tolist()
        result["within_day_w1"] = np.abs(np.sort(z.reshape(-1,384,3),axis=1)-
                                        np.sort(np.repeat(true,4,axis=1),axis=1)).mean(1).tolist()
        result["within_condition_pair_mae"] = np.mean([np.abs(z[:,i]-z[:,j]).mean((0,1))
                                                       for i in range(4) for j in range(i)],axis=0).tolist()
        result["nearest_train_scaled_mae"] = [
            float(np.abs((train-row)/span).mean((1,2)).min()) for row in z.reshape(-1,96,3)]
        return result
    return {"raw":metrics(raw),"clipped":metrics(clipped),"reference":metrics(np.repeat(true[:,None],4,axis=1)),
            "night_definition":"hourly irradiance <= 1 in native units",
            "clip_definition":"channelwise frozen Train min/max; diagnostic only"}
