"""Authorized development data views. No Final Test payload."""
import numpy as np
from data import HERE, config, index_plan, read_authorized, timestamps, digest, fit_scaler, normalize
from identity import read_json
from weather_alignment import grids, lookup
from window_builder import Windows, Timeline


class Development:
    def __init__(self):
        cfg = config()
        self.plan = index_plan(cfg)
        if self.plan != read_json(HERE/"DATA_MANIFEST.json"):
            raise ValueError("Authorized manifest mismatch")
        self.weather, self.power = read_authorized(cfg,self.plan)
        self.days = np.array([r["date"] for r in self.plan],dtype="datetime64[D]")
        self.labels = np.array([r["label"] for r in self.plan])
        self.split = np.array([r["analysis_split"] for r in self.plan])
        self.threshold = float(self.plan[0]["t05_train"])
        self.manifest_sha256 = digest(HERE/"DATA_MANIFEST.json")
        self.pt = np.concatenate([timestamps(d,15,96) for d in self.days])
        self.wt = np.concatenate([timestamps(d,60,24) for d in self.days])
        self.timeline = Timeline(self.pt,self.power.reshape(-1,3),self.wt,self.weather.reshape(-1,8))

    def windows(self, length, split):
        if split not in ("Train","Validation","Cold-Val"):
            raise ValueError("Sealed target partition")
        return Windows(self.pt,self.power.reshape(-1,3),self.wt,self.weather.reshape(-1,8),
                       np.repeat(self.split==split,96),length,split,timeline=self.timeline)

    def diffusion_context(self, length):
        weather,power = [],[]
        for day in self.days:
            pt,wt = grids(day,length)
            weather.append(lookup(wt,self.wt,self.weather.reshape(-1,8)))
            power.append(lookup(pt,self.pt,self.power.reshape(-1,3)))
        return np.array(weather),np.array(power)

    def diffusion_manifest(self, length):
        return dict(length=length,label_version=config()["t05_label_version"],
                    daily_manifest_sha256=self.manifest_sha256,
                    rows=[dict(target_day=r["date"],source_split=r["source_split"],analysis_split=r["analysis_split"],label=r["label"],
                               label_source="B2 DAILY_ECF_RESULTS.csv/T05-Train",
                               history_start=str(grids(r["date"],length)[0][0])) for r in self.plan])

    def diffusion(self, length, scaler=None):
        x,y = self.diffusion_context(length)
        if scaler is None:
            xm,xs = fit_scaler(self.weather,self.split,weather=True)
            ym,ys = fit_scaler(self.power,self.split)
            scaler = dict(version="DiffusionMinMax-v3",fit_scope="real_Train_only",
                          manifest_sha256=self.manifest_sha256,x_min=xm.tolist(),x_range=xs.tolist(),
                          y_min=ym.tolist(),y_range=ys.tolist())
        if (scaler["version"]!="DiffusionMinMax-v3" or scaler["fit_scope"]!="real_Train_only"
                or scaler["manifest_sha256"]!=self.manifest_sha256):
            raise ValueError("Diffusion scaler provenance differs")
        xm,xs,ym,ys = (np.asarray(scaler[k]) for k in ("x_min","x_range","y_min","y_range"))
        if (xm.shape!=(8,) or xs.shape!=(8,) or ym.shape!=(3,) or ys.shape!=(3,)
                or not all(np.isfinite(a).all() for a in (xm,xs,ym,ys))
                or not (xs>0).all() or not (ys>0).all()):
            raise ValueError("Invalid diffusion scaler")
        xn,mx = normalize(x,xm,xs)
        yn,my = normalize(y,ym,ys)
        return dict(x=xn,y=yn,mx=mx,my=my,split=self.split,labels=self.labels),scaler
