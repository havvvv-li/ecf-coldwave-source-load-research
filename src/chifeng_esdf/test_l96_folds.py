"""Validate the grouped classifier data contract independently of fitted weights."""
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from classifier_validation import internal_folds,fold_arrays


class GroupedValidation(unittest.TestCase):
    def test_fold_membership_and_scaler_isolation(self):
        plan=json.loads(Path("DATA_MANIFEST.json").read_text())
        folds=internal_folds(plan)
        days=np.array([r["date"] for r in plan],dtype="datetime64[D]")
        splits=np.array([r["analysis_split"] for r in plan])
        rng=np.random.default_rng(42)
        weather=rng.normal(size=(len(days),24,8))
        power=rng.normal(size=(len(days),96,3))
        x=np.zeros((len(days),48,8))
        y=np.zeros((len(days),192,3))
        held=set()
        for fold in folds:
            fit,val=fold["train"],fold["validation"]
            self.assertFalse(set(fit)&set(val))
            self.assertTrue(all(splits[i]=="Train" for i in fit+val))
            self.assertTrue(all(plan[i]["label"] in (0,1) for i in fit+val))
            self.assertEqual({plan[i]["label"] for i in fit},{0,1})
            self.assertEqual({plan[i]["label"] for i in val},{0,1})
            self.assertTrue(all(abs((days[a]-days[b]).astype(int))>3 for a in fit for b in val))
            held.update(i for i in val if plan[i]["label"]==1)
            d=SimpleNamespace(days=days,split=splits,weather=weather,power=power)
            _,scaler=fold_arrays(d,x,y,fit)
            w,p=weather.copy(),power.copy()
            excluded=np.isin(days,days[val]) | (splits!="Train")
            w[excluded],p[excluded]=1e8,1e8
            d.weather,d.power=w,p
            _,other=fold_arrays(d,x,y,fit)
            self.assertEqual(scaler,other)
        self.assertEqual(len(held),9)


if __name__=="__main__":
    unittest.main(verbosity=2)
