"""Read-only authorized data checks. No scaler fit, labels or predictions computed."""
import json
import time
import numpy as np
from data import config
from pipeline_data import Development
from weather_alignment import grids
from identity import read_json
from data import HERE, digest


def preflight():
    start = time.perf_counter()
    dev = Development()
    result = dict(load_seconds=time.perf_counter()-start, manifest_sha256=dev.manifest_sha256,
                  tz="Asia/Shanghai",t05_train=dev.threshold,groups={},lengths={})
    for split in ("Train","Validation","Cold-Val"):
        i = dev.split==split
        result["groups"][split] = dict(days=int(i.sum()),known_cold=int((dev.labels[i]==1).sum()),
            known_normal=int((dev.labels[i]==0).sum()),unknown=int((dev.labels[i]<0).sum()),
            hourly_weather_finite=np.isfinite(dev.weather[i]).sum((0,1)).tolist(),
            quarter_power_finite=np.isfinite(dev.power[i]).sum((0,1)).tolist())
    policy = read_json(HERE/"PARTITION_POLICY.json")
    if dev.days[dev.split=="Cold-Val"].astype(str).tolist()!=policy["cold_val"]:
        raise ValueError("Candidate partition policy differs")
    result["partition_policy_sha256"] = digest(HERE/"PARTITION_POLICY.json")
    result["cold_val_history_exposure"] = {}
    for length in config()["lookbacks"]:
        history = {}
        for day in dev.days[dev.split=="Cold-Val"]:
            p,w = grids(day,length)
            previous = p[:length]
            blocked = previous[~np.isin(previous,dev.pt)]
            history[str(day)] = dict(history_start=str(previous[0]),history_end=str(previous[-1]),
                first_weather_hour=str(w[0]),origin_weather_hour=str(previous[-1].astype("datetime64[h]")),
                sealed_prefix_positions=len(blocked),sealed_dates=np.unique(blocked.astype("datetime64[D]")).astype(str).tolist())
        result["cold_val_history_exposure"][str(length)] = history
        group = {}
        x,y = dev.diffusion_context(length)
        full = np.isfinite(x).all((1,2)) & np.isfinite(y).all((1,2))
        if not full[(dev.split=="Train") & (dev.labels==1)].all():
            raise ValueError("A Train cold day has incomplete joint support")
        for split in result["groups"]:
            w = dev.windows(length,split)
            use = dev.split==split
            group[split] = dict(target_positions=int(use.sum()*96),history_windows=len(w),
                target_valid=w.target_valid.sum(0).tolist(),full_diffusion_context=int(full[use].sum()),
                joint_weather_valid_slots=int(np.isfinite(x[use]).sum()),
                joint_power_valid_slots=int(np.isfinite(y[use]).sum()))
            if split=="Cold-Val":
                group[split]["by_date"] = {
                    str(d):w.target_valid[w.times[w.index].astype("datetime64[D]")==d].sum(0).tolist()
                    for d in dev.days[use]}
        result["lengths"][str(length)] = group
    return result


if __name__ == "__main__":
    print(json.dumps(preflight(),indent=2))

