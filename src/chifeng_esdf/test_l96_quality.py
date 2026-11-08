"""Synthetic integration of the 12-arm quality output and strict pairing."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from data import digest
from evaluate_synthetic import main,paired
from identity import identity,setup_scope,write_json


class QualityGrid(unittest.TestCase):
    def test_complete_grid_and_cross_variant_pairing(self):
        rng=np.random.default_rng(42)
        dev=SimpleNamespace(weather=rng.normal(size=(12,24,8)),power=rng.normal(size=(12,96,3)),
            split=np.array(["Train"]*9+["Cold-Val"]*3),labels=np.ones(12),threshold=-10.,manifest_sha256="fixture")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            root=Path(d)
            freeze=root/"freeze.json"
            write_json(freeze,dict(status="RESEARCHER_APPROVED_ESDF_SETUP_FREEZE",identity=identity(),scope=setup_scope()))
            frozen=digest(freeze)
            arms={}
            for variant in ("M0","M1"):
                for seed in (3407,42):
                    for strength in (0,5,10):
                        p=root/f"{variant}-{seed}-g{strength}";p.mkdir()
                        records=[dict(paired_id=f"{seed}-{i}",probability=.25+strength/100) for i in range(3)]
                        meta=dict(mode="formal",variant=variant,seed=seed,strength=strength,length=96,identity=identity(),
                          records=records,initial_noise_sha256=[str(seed)],artifacts=dict(freeze_sha256=frozen,artifacts={
                             "classifier.best.pt":str(seed),"diffusion_scaler.json":"s","diffusion_samples.json":"m",
                             f"{variant}.best.pt":variant}))
                        x=rng.normal(size=(3,48,8));y=rng.normal(size=(3,192,3))
                        np.savez(p/"samples.npz",x_raw=x,y_raw=y,x_clipped=x,y_clipped=y)
                        write_json(p/"samples.json",meta)
                        arms[p]=(meta,x,y,np.zeros((1,1000,18)))
            approval=root/"approval.json"
            write_json(approval,dict(status="RESEARCHER_APPROVED_QUALITY",identity=identity(),
              scope=dict(freeze_sha256=frozen,generated_manifests=[digest(p/"samples.json") for p in arms])))
            args=SimpleNamespace(freeze=freeze,approval=approval,generated_root=root,out=root/"quality.json")
            with patch("evaluate_synthetic.Development",return_value=dev),patch(
              "evaluate_synthetic.load_generated",side_effect=lambda path,length:arms[path]):
                main(args)
            report=json.loads(args.out.read_text())
            self.assertEqual(len(report["arms"]),12)
            self.assertEqual(len(report["seed_stability"]),6)
            self.assertIn("paired_to_M0",report["arms"]["M1-3407-g0"])
            self.assertIn("paired_to_lambda0",report["arms"]["M1-3407-g5"])
            a,x,y,_=arms[root/"M0-3407-g0"]
            b,z,w,_=arms[root/"M1-3407-g0"]
            with self.assertRaises(ValueError):
                paired(a,x,y,dict(b,initial_noise_sha256=["invalid"]),z,w,across_variants=True)


if __name__=="__main__":
    unittest.main(verbosity=2)
