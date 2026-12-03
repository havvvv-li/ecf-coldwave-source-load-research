"""Independent reread of exported predictions, not reuse of in-memory errors."""
import numpy as np
import pandas as pd
from h96_data import require,TARGETS

def recompute(path,rows,days):
    f=pd.read_csv(path,usecols=["method","seed","target","truth","raw","phys"],float_precision="round_trip")
    result=[]
    for (method,seed,target),block in f.groupby(["method","seed","target"]):
        for view in ("raw","phys"):
            error=block[view].to_numpy()-block.truth.to_numpy()
            observed=dict(mae=float(np.abs(error).mean()),rmse=float(np.sqrt(np.mean(error**2))),bias=float(error.mean()))
            matches=[r for r in rows if r["group"]=="all" and r["method"]==method and r["seed"]==seed
                     and r["target"]==target and r["view"]==view]
            require(len(matches)==1,"exported pointwise metric identity")
            reference=matches[0]
            require(all(np.isclose(observed[k],reference[k],rtol=0,atol=1e-8) for k in observed),"pointwise independent metrics")
            result.append(dict(domain=reference["domain"],method=method,seed=int(seed),target=target,view=view,
                               points=len(block),normalized_mae=observed["mae"]/days.span[list(TARGETS).index(target)],
                               **observed,status="PASS"))
    require(len(result)==12*3*2,"all new and anchor pointwise identities")
    return result
