"""Synthetic round-trip and augmentation checks."""
import numpy as np
from data import fit_scaler,normalize,inverse
from generate import restore
from evaluate_synthetic import evaluate
from augmentation_adapter import prefix,quarter_hour_windows,legacy_window_count,combine_training


def main():
    rng=np.random.default_rng(2)
    x=rng.normal(size=(3,24,8))
    y=rng.normal(size=(3,96,3))
    y[0,0,1]=0
    y[1,0,1]=np.nan
    xm,xs=fit_scaler(x,["Train","Train","Cold-Val"],True)
    ym,ys=fit_scaler(y,["Train","Train","Cold-Val"])
    yn,mask=normalize(y,ym,ys)
    assert np.array_equal(xm[5:7],[-1,-1]) and np.array_equal(xs[5:7],[2,2])
    assert mask[0,0,1] and not mask[1,0,1]
    assert np.allclose(inverse(yn,ym,ys,mask),y,atol=1e-6,equal_nan=True)
    raw,clipped,rates=restore((x,np.nan_to_num(y)),dict(x_min=xm,x_range=xs,y_min=ym,y_range=ys))
    assert rates[0].max()>0
    assert evaluate(*raw,x,np.nan_to_num(y))["weather"]["mmd2"]>=0
    assert evaluate(*clipped,x,np.nan_to_num(y))["power"]["mmd2"]>=0
    ids=[f"s{i}" for i in range(36)]
    assert prefix(ids,1)==prefix(ids,4)[:9] and prefix(ids,0)==[]
    assert legacy_window_count()==0
    contract=dict(status="RESEARCHER_APPROVED_H1_FEATURE_CONTRACT",horizon=1,history_steps=8,
                  weather_channels=[0],calendar=True,missing_policy="drop_window",
                  feature_order=["wind","pv","load","weather_0","hour_sin","hour_cos","weekday_sin","weekday_cos"])
    scaler=dict(fit_scope="real_Train_only",x_offset=[0]*8,x_scale=[1]*8,y_offset=[0]*3,y_scale=[1]*3)
    a,b,m=quarter_hour_windows(x,np.nan_to_num(y),ids[:3],["2022-12-13"]*3,contract,scaler)
    assert a.shape==(3*84,8,8)
    assert np.array_equal(a[0,-1,:3],y[0,11]) and np.array_equal(b[0],y[0,12])
    assert np.array_equal(a[0,0,3],x[0,0,0])
    assert all(r["target_slot"]>r["origin_slot"] for r in m)
    merged=combine_training(a[:1],b[:1],[{"split":"Train","source":"real"}],a,b,m)
    assert len(merged[2])==len(m)+1
    print("PASS Min-Max, periodic encoding, masks, raw/clipped, metrics, prefixes, causal windows")


if __name__=="__main__":
    main()
