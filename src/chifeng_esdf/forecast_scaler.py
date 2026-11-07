"""Physical input -> Train-fitted forecast standardization."""
import numpy as np


def moments(x):
    x = np.where(np.isfinite(x), x, np.nan)
    mean, std = np.nanmean(x,axis=0), np.nanstd(x,axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Empty Train channel")
    return mean, np.where(std>0,std,1.)


class ForecastScaler:
    def __init__(self, record):
        if record["version"] != "ForecastStandard-v3" or record["fit_scope"] != "real_Train_only":
            raise ValueError("Wrong scaler family")
        self.record = record
        self.offset, self.scale = np.asarray(record["offset"]), np.asarray(record["scale"])
        self.nmae = np.asarray(record["train_p95_p05"])
        if self.offset.shape != (11,) or self.scale.shape != (11,) or not (self.scale>0).all():
            raise ValueError("Invalid scaler parameters")

    @classmethod
    def fit(cls, weather, power, splits, manifest_sha256):
        mask = np.asarray(splits) == "Train"
        if not mask.any():
            raise ValueError("No real Train")
        a,b = moments(power[mask].reshape(-1,3)), moments(weather[mask].reshape(-1,8))
        limits = np.nanquantile(power[mask].reshape(-1,3), [.05,.95],axis=0)
        spread = limits[1]-limits[0]
        if not np.isfinite(spread).all() or not (spread>0).all():
            raise ValueError("Train P95-P05 must be positive for L selection")
        return cls(dict(version="ForecastStandard-v3",fit_scope="real_Train_only",
                        manifest_sha256=manifest_sha256,offset=np.r_[a[0],b[0]].tolist(),
                        scale=np.r_[a[1],b[1]].tolist(),train_p95_p05=spread.tolist()))

    def features(self, x):
        result = x.copy()
        result[..., :11] = (x[..., :11]-self.offset)/self.scale
        return result

    def targets(self, y, target):
        return ((y[...,target]-self.offset[target])/self.scale[target]).astype("float32")

    def inverse(self, y, target):
        return y*self.scale[target]+self.offset[target]

