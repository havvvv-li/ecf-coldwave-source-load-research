"""Physical-scale metrics, paired L selection and augmentation comparisons."""
import numpy as np
from weather_alignment import L_VALUES

SEEDS = (3407,42)


def metrics(actual, pred):
    if not len(actual):
        return dict(n=0,mae=None,rmse=None,r2=None)
    residual = actual-pred
    sst = np.square(actual-actual.mean()).sum()
    sse = np.square(residual).sum()
    return dict(n=len(actual),mae=float(np.abs(residual).mean()),rmse=float(np.sqrt(sse/len(actual))),
                r2=float(1-sse/sst) if sst>0 else None)


def persistence(windows,target):
    idx = windows.index[windows.target_valid[:,target]]
    return metrics(windows.power[idx,target],windows.power[idx-1,target])


def daily_errors(times, actual, pred, denominator):
    days = times.astype("datetime64[D]")
    return {str(d):float(np.mean(np.abs(actual[days==d]-pred[days==d]))/denominator)
            for d in np.unique(days)}


def compare_lengths(results):
    """Paired descriptive comparisons for joint review. Does not select L."""
    arms = {}
    for length in L_VALUES:
        reports = [results[length,s,j]["ordinary_daily_nmae"] for s in SEEDS for j in range(3)]
        days = sorted(reports[0])
        if len(days)<2 or any(set(r)!=set(days) for r in reports):
            raise ValueError("Expected common paired ordinary-Val days")
        arms[length] = {d:float(np.mean([r[d] for r in reports])) for d in days}
    best = min(arms,key=lambda length:(np.mean(list(arms[length].values())),length))
    report = {}
    for length, arm in arms.items():
        if arm.keys()!=arms[best].keys():
            raise ValueError("L arms do not share ordinary-Val days")
        delta = np.array([arm[d]-arms[best][d] for d in arm])
        se = delta.std(ddof=1)/np.sqrt(len(delta))
        report[str(length)] = dict(nmae=float(np.mean(list(arm.values()))),
            paired_delta=float(delta.mean()),paired_se=float(se),cold_counts=[results[length,s,j]["cold"]["n"] for s in SEEDS for j in range(3)],
            daily_nmae=arm)
    return dict(status="AWAITING_JOINT_L_REVIEW",ordinary_minimum_reference_L=best,comparisons=report,
                review_basis="Compare paired ordinary error, seed stability, Cold-Val coverage, and runtime; no automatic selection.")

