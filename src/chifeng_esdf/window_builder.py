"""H=1 and S=1 with exact timestamp continuity and split by target."""
import numpy as np
from weather_alignment import align, grids, QUARTER


def calendar(times):
    minute = times.astype("datetime64[m]").astype("int64") % 1440
    weekday = (times.astype("datetime64[D]").astype("int64") + 3) % 7
    a, b = 2*np.pi*minute/1440, 2*np.pi*weekday/7
    return np.column_stack((np.sin(a), np.cos(a), np.sin(b), np.cos(b)))


class Timeline:
    def __init__(self, power_times, power, weather_times, weather):
        self.times = np.asarray(power_times,dtype="datetime64[m]")
        self.power = np.asarray(power,dtype=np.float32)
        if len(self.times)!=len(power) or (np.diff(self.times)<=np.timedelta64(0,"m")).any():
            raise ValueError("Expected a unique ascending power index")
        self.features = np.column_stack((power,align(self.times,weather_times,weather),
                                         calendar(self.times))).astype("float32")
        bad_row = ~np.isfinite(self.features).all(1)
        bad_step = np.r_[False,np.diff(self.times)!=QUARTER]
        self.row_sum,self.step_sum = np.r_[0,bad_row.cumsum()],np.r_[0,bad_step.cumsum()]


class Windows:
    def __init__(self, power_times, power, weather_times, weather, targets, length, source, timeline=None):
        self.timeline = timeline if timeline is not None else Timeline(power_times,power,weather_times,weather)
        self.times,self.power,self.features = self.timeline.times,self.timeline.power,self.timeline.features
        self.length,self.source = length,source
        row_sum,step_sum = self.timeline.row_sum,self.timeline.step_sum
        positions = np.flatnonzero(targets)
        positions = positions[positions >= length]
        starts = positions-length
        self.index = positions[(row_sum[positions] == row_sum[starts]) &
                               (step_sum[positions+1] == step_sum[starts+1])]
        self.target_valid = np.isfinite(self.power[self.index])

    def __len__(self):
        return len(self.index)

    def batch(self, rows, scaler, target):
        slots = self.index[rows]
        history = self.features[slots[:,None]+np.arange(-self.length,0)]
        return scaler.features(history), scaler.targets(self.power[slots],target)


def synthetic_windows(day, weather, power, length, sample_id):
    ptime, wtime = grids(day, length)
    if weather.shape != (len(wtime),8) or power.shape != (len(ptime),3):
        raise ValueError("Synthetic shape incompatible with local-clock contract")
    result = Windows(ptime, power, wtime, weather, np.arange(len(ptime))>=length, length, sample_id)
    if len(result) != 96 or not result.target_valid.all():
        raise ValueError("Expected 96 complete H=1 windows")
    return result
