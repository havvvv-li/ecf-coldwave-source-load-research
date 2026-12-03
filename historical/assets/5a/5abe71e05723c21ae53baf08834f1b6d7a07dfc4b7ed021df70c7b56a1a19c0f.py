"""Frozen, weather-only H96-P features. No filesystem writes during build."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from h96_data import require
from cold_weights import severity

MODEL_KEYS = ("raw_temperature", "state_hourly", "history_valid_mask",
              "state_support_mask", "daily")


def guard_final_test(dates):
    dates = np.asarray(dates, dtype="datetime64[D]")
    require(np.all((dates >= np.datetime64("2022-01-01")) &
                   (dates < np.datetime64("2022-12-01"))), "Final Test sealed / date outside development")


def assert_timestamps(dates, timestamps, quarter_timestamps=None):
    guard_final_test(dates)
    expected = np.asarray(dates).astype("datetime64[h]")[:, None] + np.arange(-96, 24).astype("timedelta64[h]")
    require(np.array_equal(timestamps, expected), "weather timestamp alignment")
    if quarter_timestamps is not None:
        quarter = np.asarray(dates).astype("datetime64[m]")[:, None] + (np.arange(96)*15).astype("timedelta64[m]")
        require(np.array_equal(quarter_timestamps, quarter), "quarter timestamp alignment")
        require(np.array_equal(quarter.astype("datetime64[h]"), np.repeat(expected[:, 96:], 4, axis=1)),
                "hour-to-quarter alignment")


def _mapping(values):
    unique, inverse = np.unique(values, return_inverse=True)
    ranks = rankdata(values, method="average") / len(values)
    target = np.array([ranks[np.flatnonzero(inverse == i)[0]] for i in range(len(unique))])
    return dict(x=unique.tolist(), y=target.tolist())


def _map(values, mapping):
    return np.interp(values, mapping["x"], mapping["y"])


def _source(days, frozen_threshold=None):
    dates = np.asarray(days.dates)
    guard_final_test(dates)
    expected = np.arange("2022-01-01", "2022-12-01", dtype="datetime64[D]")
    require(np.array_equal(dates, expected), "contiguous canonical development dates required")
    train = np.asarray(days.domains["Train"])
    require(np.array_equal(train, np.arange(263)), "Train boundary changed")
    require(np.array_equal(days.history_train, np.arange(1, 263)), "262 legal Train targets required")
    weather = np.asarray(days.weather, dtype=np.float64)
    require(weather.shape == (len(dates), 24, 8) and np.isfinite(weather).all(), "weather shape / finite")
    if hasattr(days, "weather_times"):
        expected_weather = dates.astype("datetime64[h]")[:, None] + np.arange(24).astype("timedelta64[h]")
        require(np.array_equal(days.weather_times, expected_weather), "source weather timestamp alignment")
    temp = weather[..., 0].ravel()
    threshold = (float(np.quantile(temp[:263*24], .1)) if frozen_threshold is None
                 else float(frozen_threshold))
    cooling = np.zeros_like(temp)
    cooling[6:] = np.maximum(temp[:-6] - temp[6:], 0)
    right = np.arange(len(temp)) + 1
    lengths = np.minimum(right, 72)
    prefix = np.r_[0., np.cumsum(np.maximum(threshold-temp, 0))]
    exposure = prefix[right] - prefix[right-lengths]
    raw = np.column_stack((-temp, cooling, exposure))
    support = np.ones_like(raw, dtype=bool)
    support[:6, 1] = False
    return weather, temp, raw, support, lengths, threshold


def build_features(days, frozen=None):
    """Return (dict of numpy arrays indexed by ALL days, JSON-compatible transforms).

    Train targets remain days.history_train (262); Jan 1 is context only.
    P3--P6 consume exactly the same state_hourly and state_support_mask.
    """
    if frozen is not None:
        require(frozen['schema_version'] == 1 and frozen['fit_scope'] == 'real_Train_only'
                and frozen['train_dates'] == list(map(str,days.dates[:263]))
                and frozen['legal_daily_dates'] == list(map(str,days.dates[days.history_train])),
                'frozen P4 transform support')
    weather, temp, raw, support, lengths, threshold = _source(
        days, None if frozen is None else frozen['low_temperature_threshold'])
    n = len(days.dates)
    train_hours = np.arange(263*24)
    daily_raw = np.column_stack((raw[:, 0].reshape(n,24).max(1),
                                raw[:, 1].reshape(n,24).max(1), raw[:, 2].reshape(n,24).mean(1)))
    if frozen is None:
        daily_maps = [_mapping(daily_raw[days.history_train, j]) for j in range(3)]
        hourly_maps = daily_maps
        tmean, tstd = float(temp[train_hours].mean()), float(temp[train_hours].std())
        tstd = tstd if tstd > 0 else 1.
    else:
        daily_maps = frozen['daily_mapping']
        hourly_maps = frozen['hourly_mapping']
        tmean, tstd = frozen['temperature_mean'], frozen['temperature_std']
    mapped = np.column_stack([_map(raw[:, j], hourly_maps[j]) for j in range(3)])
    state = np.where(support, mapped, 0.)
    daily = np.column_stack([_map(daily_raw[:, j], daily_maps[j]) for j in range(3)])
    index = np.arange(n)[:, None]*24 + np.arange(-96,24)[None, :]
    valid = index >= 0
    safe = np.maximum(index, 0)
    def gather(array):
        result = array[safe].copy()
        result[~valid] = 0
        return result
    timestamps = days.dates.astype("datetime64[h]")[:,None] + np.arange(-96,24).astype("timedelta64[h]")
    quarter = days.dates.astype("datetime64[m]")[:,None] + (np.arange(96)*15).astype("timedelta64[m]")
    assert_timestamps(days.dates, timestamps, quarter)
    r_start = timestamps - (gather(lengths)-1).astype("timedelta64[h]")
    r_start[~valid] = np.datetime64("NaT")
    features = dict(raw_temperature=gather((temp-tmean)/tstd)[...,None].astype("float32"),
                    state_hourly=gather(state).astype("float32"),
                    history_valid_mask=valid.astype("float32"),
                    state_support_mask=gather(support).astype("float32"), daily=daily.astype("float32"),
                    weather_context=gather(weather.reshape(-1,8)),
                    state_raw=gather(raw), daily_raw=daily_raw,
                    c_support_hours=gather(np.where(np.arange(len(temp)) >= 6, 6, 0)),
                    r_support_hours=gather(lengths), r_support_start=r_start, timestamps=timestamps,
                    quarter_timestamps=quarter, quarter_hour_index=np.repeat(np.arange(24),4))
    transforms = dict(schema_version=1, fit_scope="real_Train_only",
                      train_dates=list(map(str, days.dates[:263])),
                      legal_daily_dates=list(map(str, days.dates[days.history_train])),
                      temperature_mean=tmean, temperature_std=tstd,
                      low_temperature_threshold=threshold, hourly_mapping=hourly_maps,
                      daily_mapping=daily_maps,
                      hourly_policy="reuse original A3 daily Train midrank on hourly raw(-T,C,R); endpoint interpolation; no extra zscore",
                      daily_policy="262 legal Train dates original A3 midrank; no extra zscore",
                      C_policy="global lag6; first6 zero and unsupported",
                      R_policy="global prefix sum; current inclusive; min(hours since Jan1,72)")
    return features, transforms


def validate_frozen_transforms(days, frozen):
    """Read-only preflight: exact canonical regeneration, no audit/file writes."""
    if isinstance(frozen, (str, Path)):
        frozen = json.loads(Path(frozen).read_text(encoding="utf-8-sig"))
    _, canonical = build_features(days)
    require(frozen == canonical, "frozen process transforms differ from canonical Train-only regeneration")
    return True


def audit_features(days, root):
    """Write feature-specific proof artifacts; return JSON-compatible proof."""
    root = Path(root)
    features, transforms = build_features(days)
    original, _, threshold, lengths, components = severity(days)
    require(threshold == transforms["low_temperature_threshold"], "A3 threshold reconstruction")
    require(np.allclose(features["daily_raw"], original, rtol=0, atol=1e-10), "A3 raw reconstruction")
    reconstructed = np.column_stack([_map(features["daily_raw"][:,j], transforms["daily_mapping"][j]) for j in range(3)])
    require(np.array_equal(reconstructed, components), "A3 original daily midrank reconstruction")
    ids = days.history_train
    frozen = pd.read_csv(root / "C_R_TRAIN_SEVERITY.csv")
    require(frozen.date.tolist() == list(map(str,days.dates[ids])), "frozen severity date identity")
    columns = ["min_temperature", "max_6h_cooling", "mean_72h_degree_hours", "severity_T", "severity_C", "severity_R"]
    actual = np.column_stack((-original[ids,0], original[ids,1:], reconstructed[ids]))
    errors = np.abs(actual-frozen[columns].to_numpy())
    require(np.all(errors <= 1e-10), "frozen A3 severity CSV mismatch")
    rows = pd.DataFrame(dict(date=list(map(str,days.dates[ids]))))
    for j, name in enumerate(columns):
        rows[name] = actual[:,j]
        rows[name+"_frozen"] = frozen[name].to_numpy()
        rows[name+"_abs_error"] = errors[:,j]
    rows["pass"] = True
    rows.to_csv(root / "P_A3_SEVERITY_RECONSTRUCTION.csv", index=False)
    mask = features["history_valid_mask"]
    support = features["state_support_mask"]
    pd.DataFrame(dict(date=list(map(str,days.dates)), valid_history_hours=mask[:,:96].sum(1).astype(int),
                      valid_future_hours=mask[:,96:].sum(1).astype(int),
                      supported_T=support[:,:,0].sum(1).astype(int), supported_C=support[:,:,1].sum(1).astype(int),
                      supported_R=support[:,:,2].sum(1).astype(int),
                      minimum_target_R_hours=lengths.min(1),
                      earliest_context_R_support=features['r_support_start'][:,0].astype(str),
                      target_midnight_R_support=features['r_support_start'][:,96].astype(str),
                      legal_train=np.isin(np.arange(len(days.dates)),ids))).to_csv(root / "P_HISTORY_SUPPORT_AUDIT.csv",index=False)
    pd.DataFrame(dict(date=list(map(str,days.dates)), context_start=features["timestamps"][:,0].astype(str),
                      context_end=features["timestamps"][:,-1].astype(str),
                      target_start=features["timestamps"][:,96].astype(str), quarter_alignment_pass=True)).to_csv(root / "P_STATE_TEMPORAL_AUDIT.csv",index=False)
    (root / "P_TRAIN_ONLY_TRANSFORMS.json").write_text(json.dumps(transforms, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    return dict(pass_=True, legal_train_targets=len(ids), max_severity_error=float(errors.max()),
                original_midrank_exact=True, final_test_sealed=True,
                artifacts=["P_A3_SEVERITY_RECONSTRUCTION.csv", "P_HISTORY_SUPPORT_AUDIT.csv", "P_STATE_TEMPORAL_AUDIT.csv", "P_TRAIN_ONLY_TRANSFORMS.json"])
