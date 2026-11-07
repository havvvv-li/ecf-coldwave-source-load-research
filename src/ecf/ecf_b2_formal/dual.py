"""B2 additive dual-track implementation; reuses frozen B1 daily/T05 primitives."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ecf_b1_final'))
from ecf import Threshold, daily_temperature, fit_t05
import numpy as np
import pandas as pd

TZ='Asia/Shanghai'

def crop_with_context(daily,start,end):
    first=pd.Timestamp(start,tz=TZ);last=pd.Timestamp(end,tz=TZ)
    context=max(daily.index.min(),first-pd.Timedelta(days=30))
    return daily.loc[context:last]

def validate_temperature_source(path,version,expected_hash,actual_hash):
    if version=='L-B' and ('plus1' in str(path).lower() or Path(path).name!='liaoning_era5_oracle_hourly_2024.csv'):
        raise ValueError('L-B requires verified unshifted valid-time panel')
    if expected_hash!=actual_hash:raise ValueError('Input SHA mismatch')

def hourly_chifeng(native):
    """Retain one real hourly block value only when exactly four finite equal slots exist."""
    if native.index.has_duplicates or not native.index.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered native Chifeng times')
    if (native.index!=native.index.floor('15min')).any():raise ValueError('Off-grid Chifeng')
    groups=native.resample('h')
    count=groups.count();size=groups.size();same=groups.nunique()==1
    return groups.first().where((count==4)&(size==4)&same)

def fit_references(daily,splits):
    """Always fit by declared date boundaries, never by loader/test subset."""
    start=splits['Train'][0]
    return {scheme:fit_t05(daily,start,splits[end][1],scheme)
            for scheme,end in [('Train','Train'),('Dev','Validation'),('All','Test')]}

def ensure_use(threshold,purpose):
    allowed={'Train':{'main','training','generation','sensitivity','retrospective'},
             'Dev':{'sensitivity','retrospective'},'All':{'retrospective'}}
    if purpose not in allowed.get(threshold.reference,set()):
        raise ValueError('Threshold reference not permitted for this purpose')

def compute_dual(daily,partition,threshold,target_start=None,target_end=None):
    """Target-only partitions; pre-support daily values are past context, not fit data."""
    if daily.index.tz is None or daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise ValueError('Explicit unique sorted timezone-aware daily calendar required')
    if not daily.index.tz_convert(TZ).equals(daily.index.tz_convert(TZ).normalize()):
        raise ValueError('Local midnight required')
    if not daily.index.equals(pd.date_range(daily.index.min(),daily.index.max(),freq='D')):
        raise ValueError('Missing dates must be explicit NaN')
    if not isinstance(threshold,Threshold):raise ValueError('Explicit threshold identity required')
    if not partition.index.equals(daily.index):raise ValueError('Aligned partitions required')
    if not set(partition.dropna()).issubset({'History','Train','Validation','Test'}):
        raise ValueError('Unknown split')
    order={'History':-1,'Train':0,'Validation':1,'Test':2}
    if partition.isna().any() or (partition.map(order).diff().dropna()<0).any():raise ValueError('Split order invalid')
    start=pd.Timestamp(target_start) if target_start is not None else daily.index.min()
    end=pd.Timestamp(target_end) if target_end is not None else daily.index.max()
    if start.tzinfo is None:start=start.tz_localize(TZ)
    if end.tzinfo is None:end=end.tz_localize(TZ)
    result=[]
    for i,d in enumerate(daily.index):
        if d<start or d>end or partition.iloc[i]=='History':continue
        row=dict(date=d,split=partition.iloc[i],daily_temperature=daily.iloc[i],
                 ECI_sig=np.nan,ECI_accl=np.nan,ECF_continuous=np.nan,cold_label='UNDETERMINED',
                 label_valid=False,ecf_value_valid=False,label_invalid_reason='',ecf_invalid_reason='',
                 T05_scheme=threshold.reference,T05_value=threshold.value)
        if not np.isfinite(threshold.value):row['label_invalid_reason']='INVALID_T05'
        elif i+2>=len(daily):row['label_invalid_reason']='INSUFFICIENT_FORWARD_3_DAYS'
        elif not (partition.iloc[i:i+3]==partition.iloc[i]).all():row['label_invalid_reason']='FORWARD_PARTITION_BOUNDARY'
        else:
            future=daily.iloc[i:i+3].to_numpy(float)
            if not np.isfinite(future).all():row['label_invalid_reason']='INVALID_FORWARD_TEMPERATURE'
            else:
                sig=float(future.mean()-threshold.value)
                row.update(ECI_sig=sig,label_valid=True,cold_label='COLD' if sig<0 else 'NONCOLD')
        if not row['label_valid']:row['ecf_invalid_reason']='LABEL_INVALID:'+row['label_invalid_reason']
        elif i<30:row['ecf_invalid_reason']='INSUFFICIENT_PAST_30_DAYS'
        else:
            past=daily.iloc[i-30:i].to_numpy(float)
            if not np.isfinite(past).all():row['ecf_invalid_reason']='INVALID_PAST_TEMPERATURE'
            else:
                accl=float(daily.iloc[i:i+3].mean()-past.mean())
                value=min(0.,-row['ECI_sig']*min(-1.,accl))
                if (value<0)!=(row['cold_label']=='COLD'):
                    raise ArithmeticError('Dual-track sign mismatch: '+str(d))
                row.update(ECI_accl=accl,ECF_continuous=value,ecf_value_valid=True)
        result.append(row)
    return pd.DataFrame(result).set_index('date')
