"""Optional independent synthetic diagnostic, never a training filter."""
import numpy as np


def diagnose(target_and_next_two, t05_train, prior_30=None):
    result = dict(label_valid=False, cold_label=None, ecf_value_valid=False, ecf=None,
                  reason="MISSING_GENERATED_FORWARD_THREE_DAYS")
    if target_and_next_two is None:
        return result
    temp = np.asarray(target_and_next_two, dtype=float)
    if temp.shape != (3,24) or not np.isfinite(temp).all() or not np.isfinite(t05_train):
        return dict(result,reason="INVALID_GENERATED_FORWARD_TEMPERATURE_OR_THRESHOLD")
    daily = (temp.min(1)+temp.max(1))/2
    sig = float(daily.mean()-t05_train)
    result.update(label_valid=True,cold_label=int(sig<0),reason="",eci_sig=sig)
    if prior_30 is not None:
        past = np.asarray(prior_30,dtype=float)
        if past.shape == (30,24) and np.isfinite(past).all():
            accl = float(daily.mean()-((past.min(1)+past.max(1))/2).mean())
            result.update(ecf_value_valid=True,ecf=min(0.,-sig*min(-1.,accl)))
    return result

