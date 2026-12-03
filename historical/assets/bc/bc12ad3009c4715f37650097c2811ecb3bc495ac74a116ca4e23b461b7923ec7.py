import hashlib
import json
from pathlib import Path

import numpy as np

NATIVE = "CHIFENG_TRAIN_ORDINARY_VAL_NATIVE.npz"
PHYS = "REAL_PV_PHYS_DEVELOPMENT.npz"
SCALER = "diffusion_scaler_seed3407.json"
POOL = "train_cold.npz"
TARGETS = ("wind", "pv", "load")
EXPECTED = {
    NATIVE: "558b790a2bcd55ccc7151719022048b9a2f9c1f88ed1f4483d55f29b76b674fe",
    PHYS: "7dce433e2634cfb5a9c3a27fd71970f78f4c17cda83bd7cc720005dd44d3668c",
    SCALER: "b90b5ef4bed3e46526a06cd08861eb4a8eba501e49fdca62c567c87ff9bb4759",
    POOL: "0735d9692bbc65b0799fcd432ed64eb75f27600875933708049f994245e960ad",
    "RUN_IDENTITY.json": "0386c590a543f35020b025b7d4f76cfdf2e074731dc72ae5a23997eecc6d2e74",
    "train_cold_COMPLETE.json": "7901cc532dd9520c488cc8f967813c31f40b5d9a6fc50203507250d74db6ca08",
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def grid(dates, n, delta):
    return dates[:, None].astype("datetime64[m]") + np.arange(n) * np.timedelta64(delta, "m")

def label_phys(y, night):
    y = y.copy()
    y[..., 1] = np.where(night, 0, y[..., 1])
    return y

def project(y, night):
    p = y.copy()
    p[..., 1] = np.where(night, 0, np.maximum(0, p[..., 1]))
    return p

class Days:
    def __init__(self, dates, weather, power, night, alt, domains, cold, generated, draw):
        self.dates, self.weather, self.power, self.night = dates, weather, power, night
        self.domains, self.cold, self.draw = domains, cold, draw
        self.generated = label_phys(generated, night[cold, None])
        train = domains["Train"]
        index = {d: i for i, d in enumerate(dates)}
        self.previous = np.array([index.get(d - np.timedelta64(1, "D"), -1) for d in dates])
        self.history_train = train[np.isin(self.previous[train], train)]
        for ids in (domains["Ordinary Val"], domains["Cold-Val"]):
            require(np.all(self.previous[ids] >= 0), "missing exact previous day")
        self.ymean = power[train].mean((0, 1))
        self.yscale = power[train].std((0, 1))
        self.span = np.ptp(power[train], axis=(0, 1))
        require(np.all(self.yscale > 0), "constant training target")
        self.ramp = np.quantile(np.abs(np.diff(power[train], axis=1)), .90, axis=(0, 1))
        self.pv_threshold = .01 * self.span[1]
        self.y = ((power - self.ymean) / self.yscale).astype("float32")
        self.aug_y = ((self.generated - self.ymean) / self.yscale).astype("float32")
        quarter = np.broadcast_to(np.arange(96), power.shape[:2])
        weekday = np.broadcast_to((dates.astype(int)[:, None] + 3) % 7, quarter.shape)
        year = np.broadcast_to((dates - dates.astype("datetime64[Y]")).astype(int)[:, None], quarter.shape)
        cycles = [fn(2 * np.pi * value / period)
                  for value, period in ((quarter, 96), (weekday, 7), (year, 365))
                  for fn in (np.sin, np.cos)]
        raw_x = np.concatenate((np.repeat(weather, 4, axis=1),
                                np.stack([*cycles, alt], axis=-1)), axis=-1)
        mean = raw_x[train].mean((0, 1))
        scale = raw_x[train].std((0, 1))
        self.x = ((raw_x - mean) / np.where(scale > 0, scale, 1)).astype("float32")
        self.transforms = dict(feature_mean=mean.tolist(), feature_std=scale.tolist(),
                               power_mean=self.ymean.tolist(), power_std=self.yscale.tolist(),
                               power_span=self.span.tolist(), ramp_threshold=self.ramp.tolist(),
                               pv_effective_threshold=float(self.pv_threshold))

    def history(self, ids):
        prior = self.previous[ids]
        require(np.all(prior >= 0), "history before development support")
        return self.y[prior]

def load(root):
    paths = {name: root / ("data" if name in (NATIVE, PHYS, SCALER) else "wcsl") / name
             for name in EXPECTED}
    hashes = {name: sha(path) for name, path in paths.items()}
    require(hashes == EXPECTED, "frozen data identity mismatch")
    identity = read(paths["RUN_IDENTITY.json"])
    receipt = read(paths["train_cold_COMPLETE.json"])
    require(identity["identity"]["assets"] == {"dev": hashes[NATIVE], "scaler": hashes[SCALER]},
            "WCSL source identity")
    require(receipt["binding"]["run_sha256"] == hashes["RUN_IDENTITY.json"] and
            receipt["binding"]["arm"] == "W8" and receipt["binding"]["seed"] == 3407 and
            receipt["binding"]["group"] == "train_cold" and receipt["count"] == 36 and
            receipt["files"][POOL] == hashes[POOL], "WCSL receipt binding")
    scaler = read(paths[SCALER])
    require(scaler["fit_scope"] == "real_Train_only", "Scaler scope")
    with np.load(paths[NATIVE], allow_pickle=False) as native, \
         np.load(paths[PHYS], allow_pickle=False) as phys, \
         np.load(paths[POOL], allow_pickle=False) as pool:
        dates = np.arange("2022-01-01", "2022-12-01", dtype="datetime64[D]")
        time = grid(dates, 96, 15)
        require(np.array_equal(phys["time"], time.ravel()), "development timestamp grid")
        native_dates = native["dates"].astype("datetime64[D]")
        require(np.array_equal(native_dates, dates[:-3]), "native date identity")
        require(np.array_equal(native["power_times"].astype("datetime64[m]"), time[:-3]) and
                np.array_equal(native["weather_times"].astype("datetime64[m]"), grid(native_dates, 24, 60)),
                "native timestamps")
        domains = {"Train": np.flatnonzero(dates < np.datetime64("2022-09-21")),
                   "Ordinary Val": np.flatnonzero((dates >= np.datetime64("2022-09-21")) &
                                                  (dates < np.datetime64("2022-11-28"))),
                   "Cold-Val": np.flatnonzero(dates >= np.datetime64("2022-11-28"))}
        train = domains["Train"]
        require(np.array_equal(native["split"], np.repeat(["Train", "Validation"], [263, 68])),
                "native split identity")
        cold = np.flatnonzero((native["labels"] == 1) & (native["split"] == "Train"))
        require(len(cold) == 9 and np.array_equal(dates[cold], pool["dates"]), "Train Cold dates")
        values = phys["values"].reshape(len(dates), 96, 17)
        hourly = values[:, ::4, 3:11]
        require(np.array_equal(values[:, :, 3:11], np.repeat(hourly, 4, axis=1)), "hourly weather grid")
        require(np.array_equal(hourly[:-3], native["weather_hourly"]), "native hourly weather")
        require(np.array_equal(hourly[cold], pool["weather"]), "WCSL per-date weather")
        night = phys["mask"].reshape(len(dates), 96)
        alt = phys["alt"].reshape(len(dates), 96)
        power = values[:, :, :3]
        require(np.array_equal(power[:-3], label_phys(native["power_15min"], night[:-3])),
                "native to Phys transformation")
        generated = pool["raw"]
        draw = pool["draw"]
        require(generated.shape == (9, 4, 96, 3) and np.array_equal(draw, np.arange(4)),
                "WCSL shape and draw order")
        recovered = pool["normalized"].astype("float64") * scaler["y_range"] + scaler["y_min"]
        require(np.allclose(recovered, generated, atol=1e-9, rtol=0), "WCSL inverse scaling")
        for array in (power, hourly, generated, alt):
            require(np.isfinite(array).all(), "nonfinite input")
        days = Days(dates, hourly, power, night, alt, domains, cold, generated, draw)
    return days, hashes
