"""Read-only fixed-L preflight. No model fitting or prediction."""
import json
from pathlib import Path
from classifier_validation import internal_folds
from data import HERE
from preflight import preflight

if __name__=="__main__":
    full=preflight()
    plan=json.loads((HERE/"DATA_MANIFEST.json").read_text())
    def classes(ids):
        return {str(c):sum(plan[i]["label"]==c for i in ids) for c in (0,1)}
    assert plan[-1]["date"]=="2022-11-30"
    l96=full["lengths"]["96"]
    assert l96["Validation"]["target_valid"]==[6528]*3
    assert l96["Cold-Val"]["by_date"]=={d:[96]*3 for d in ("2022-11-28","2022-11-29","2022-11-30")}
    assert not any(r["sealed_prefix_positions"] for r in full["cold_val_history_exposure"]["96"].values())
    print(json.dumps(dict(groups=full["groups"],length96=l96,manifest_sha256=full["manifest_sha256"],
            load_seconds=full["load_seconds"],final_test_start="2022-12-01",
            cold_history=full["cold_val_history_exposure"]["96"],
            folds=[dict(positive_days=f["positive_days"],fit=classes(f["train"]),
                        validation=classes(f["validation"])) for f in internal_folds(plan)]),indent=2))
