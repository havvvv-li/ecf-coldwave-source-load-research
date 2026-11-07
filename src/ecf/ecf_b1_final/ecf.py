"""Independent Note 1 implementation. No I/O and no implicit threshold fitting."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

TZ = 'Asia/Shanghai'

@dataclass(frozen=True)
class Threshold:
    value: float
    reference: str
    start: str
    end: str
    valid_days: int
    method: str = 'linear'

def daily_temperature(temperature, frequency, plausible_range=(-90.,60.)):
    """Strict local days; duplicate rows reject, off-grid rows invalidate affected days."""
    s = temperature.copy()
    if not isinstance(s.index, pd.DatetimeIndex) or s.index.tz is None:
        raise ValueError('Explicit timezone required')
    s.index = s.index.tz_convert(TZ)
    if s.index.has_duplicates or not s.index.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered timestamps')
    step = pd.Timedelta(frequency)
    invalid_days=s.index[s.index != s.index.floor(frequency)].normalize().unique()
    axis = pd.date_range(s.index.min().normalize(), s.index.max().normalize()+pd.Timedelta(days=1),
                         freq=frequency, inclusive='left')
    s = s.reindex(axis).replace([np.inf,-np.inf],np.nan)
    if plausible_range is not None:
        s=s.where(s.between(*plausible_range))
    r = s.resample('D')
    daily = (r.max()+r.min())/2
    return daily.where((r.count() == int(pd.Timedelta(days=1)/step)) & ~daily.index.isin(invalid_days))

def fit_t05(daily, start, end, reference):
    if reference not in {'Train','Dev','All'}:
        raise ValueError('Reference identity required')
    values = daily.loc[start:end].dropna().to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('No finite reference')
    return Threshold(float(np.quantile(values,.05,method='linear')),reference,str(start),str(end),len(values))

def compute_ecf(daily, partition, threshold):
    """Target d uses d:d+2 and d-30:d-1. Later partition cannot supply forward days."""
    if daily.index.tz is None or not isinstance(threshold,Threshold) or not np.isfinite(threshold.value):
        raise ValueError('Timezone and finite explicitly fitted threshold required')
    if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise ValueError('Nonunique or unordered days')
    local_days=daily.index.tz_convert(TZ)
    if not local_days.equals(local_days.normalize()):
        raise ValueError('Daily dates must represent local midnight')
    if not daily.index.equals(pd.date_range(daily.index.min(),daily.index.max(),freq='D')):
        raise ValueError('Missing dates must be explicitly reindexed to NaN')
    if not partition.index.equals(daily.index) or partition.isna().any():
        raise ValueError('Partition identity required for every day')
    if not set(partition).issubset({'Train','Validation','Test'}):
        raise ValueError('Unknown partition')
    order={'Train':0,'Validation':1,'Test':2}
    if (partition.map(order).diff().dropna()<0).any():
        raise ValueError('Nonchronological partition')
    out=[]
    for i,d in enumerate(daily.index):
        row=dict(date=d,partition=partition.iloc[i],t05_reference=threshold.reference,
                 ecf=np.nan,label='UNDETERMINED',reason='')
        if i<30: row['reason']='INSUFFICIENT_PAST_30_DAYS'
        elif i+2>=len(daily): row['reason']='INSUFFICIENT_FORWARD_3_DAYS'
        elif not (partition.iloc[i:i+3]==partition.iloc[i]).all(): row['reason']='FORWARD_PARTITION_BOUNDARY'
        else:
            past=daily.iloc[i-30:i].to_numpy(float)
            future=daily.iloc[i:i+3].to_numpy(float)
            if not np.isfinite(past).all() or not np.isfinite(future).all(): row['reason']='MISSING_REQUIRED_TEMPERATURE'
            else:
                sig=float(future.mean()-threshold.value)
                accl=float(future.mean()-past.mean())
                row.update(eci_sig=sig,eci_accl=accl,ecf=min(0.,-sig*min(-1.,accl)))
                row['label']='COLD' if row['ecf']<0 else 'NON_COLD'
        out.append(row)
    return pd.DataFrame(out).set_index('date')
