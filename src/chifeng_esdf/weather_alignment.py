"""Local Asia/Shanghai clock, fixed UTC+08 in 2022."""
import numpy as np

L_VALUES = (4, 16, 48, 96, 192, 225, 288)
QUARTER = np.timedelta64(15, "m")
HOUR = np.timedelta64(1, "h")


def grids(day, length):
    if length not in L_VALUES:
        raise ValueError("Unregistered lookback")
    midnight = np.datetime64(day, "m")
    if midnight != midnight.astype("datetime64[D]"):
        raise ValueError("Target day must start at local midnight")
    power = midnight + np.arange(-length, 96) * QUARTER
    weather = np.arange(power[0].astype("datetime64[h]"), midnight + np.timedelta64(1, "D"), HOUR)
    return power, weather


def align(power_times, weather_times, values):
    """Match floor(timestamp to hour), returning NaNs for unavailable hours."""
    power_times = np.asarray(power_times, dtype="datetime64[m]")
    weather_times = np.asarray(weather_times, dtype="datetime64[m]")
    if (np.isnat(weather_times).any() or (weather_times != weather_times.astype("datetime64[h]")).any()
            or (np.diff(weather_times) <= np.timedelta64(0, "m")).any() or len(weather_times) != len(values)):
        raise ValueError("Expected unique ascending native hourly timestamps")
    return lookup(power_times.astype("datetime64[h]"), weather_times, values)


def lookup(times, source_times, values):
    positions = np.searchsorted(source_times, times)
    result = np.full((len(times), values.shape[-1]), np.nan, dtype=values.dtype)
    if len(source_times):
        safe = positions.clip(max=len(source_times)-1)
        present = source_times[safe] == times
        result[present] = values[safe[present]]
    return result

