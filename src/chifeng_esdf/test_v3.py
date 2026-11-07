import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from acceptance import OracleScore, OracleClassifier
from augmentation_adapter import load_generated, scenarios, TrainingWindows, prefix, verify_augmentation_arm
from data import config, digest, index_plan, read_authorized, fit_scaler
from ecf_guidance import diagnose
from evaluate_synthetic import quality, paired
from forecast_evaluate import SEEDS, persistence, compare_lengths
from forecast_model import ForecastTCN, RECEPTIVE_FIELD
from forecast_scaler import ForecastScaler
from forecast_train import train_arm
from generate import generate
from train import run_model
from identity import authorize, freeze_selection, identity, load_checkpoint, save_checkpoint, write_json
from sde import VE, shared_noisy_epoch
from model import JointDenoiser
from weather_alignment import grids, L_VALUES
from window_builder import Windows, synthetic_windows


def fixture(length, day="2022-12-15"):
    pt,wt = grids(day,length)
    p = np.repeat(np.arange(len(pt),dtype=float)[:,None],3,axis=1)
    w = np.repeat(np.arange(len(wt),dtype=float)[:,None],8,axis=1)
    return pt,wt,p,w


class Integration(unittest.TestCase):
    def test_seven_l_timestamp_and_first_target(self):
        for length in L_VALUES:
            with self.subTest(length=length):
                pt,wt,p,w = fixture(length)
                out = synthetic_windows("2022-12-15",w,p,length,"day")
                self.assertEqual(len(out),96)
                np.testing.assert_array_equal(out.index,np.arange(length,length+96))
                self.assertEqual(len(wt),(length+3)//4+24)
                self.assertEqual(pt[length-1],np.datetime64("2022-12-14T23:45"))
                self.assertEqual(pt[length],np.datetime64("2022-12-15T00:00"))
                self.assertEqual(out.features[length-1,3],w[-25,0])
                self.assertEqual(out.features[length+40,3],w[-14,0])
                self.assertEqual(out.features[length+43,3],w[-14,0])
                self.assertEqual(out.features[length+44,3],w[-13,0])
                self.assertEqual(persistence(out,1)["mae"],1.)
                self.assertEqual(out.features[0,3],w[0,0])

    def test_target_partition_history_and_missing_gap(self):
        pt,wt,p,w = fixture(288)
        for start,split in ((96,"Train"),(192,"Validation"),(288,"Cold-Val")):
            windows = Windows(pt,p,wt,w,(np.arange(len(pt))>=start)&(np.arange(len(pt))<start+96),48,split)
            self.assertEqual(windows.index.tolist(),list(range(start,start+96)))
            self.assertEqual(windows.times[windows.index[0]-1],windows.times[start]-np.timedelta64(15,"m"))
        available = np.arange(len(pt))!=287
        result = Windows(pt[available],p[available],wt,w,pt[available]>=pt[288],48,"Cold-Val")
        self.assertEqual(len(result),48)
        self.assertEqual(result.times[result.index[0]],pt[336])

    def test_train_scaler_and_immutable_synthetic_scaling(self):
        _,_,p,w = fixture(225)
        train, valid = ["Train","Cold-Val"], ["Train"]
        ww,pp = np.stack((w,w+999)),np.stack((p,p+999))
        a = ForecastScaler.fit(ww,pp,train,"fixture")
        b = ForecastScaler.fit(ww[:1],pp[:1],valid,"fixture")
        self.assertEqual(a.record,b.record)
        for multi in (0,1,2,4):
            ids = list(map(str,range(36)))
            self.assertEqual(prefix(ids,multi),ids[:9*multi])
            self.assertEqual(a.record,b.record)
        self.assertGreater(a.targets(p+999,0).max(),5)
        for is_weather,src in ((True,ww),(False,pp)):
            np.testing.assert_array_equal(fit_scaler(src,train,is_weather),fit_scaler(src[:1],valid,is_weather))

    def test_ecf_dual_support_and_quality(self):
        self.assertFalse(diagnose(None,0)["label_valid"])
        temperatures = np.repeat(np.array([-3.,1.,-1.])[:,None],24,axis=1)
        self.assertEqual(diagnose(temperatures,0)["cold_label"],1)
        self.assertFalse(diagnose(temperatures,0)["ecf_value_valid"])
        self.assertLess(diagnose(temperatures,0,np.ones((30,24)))["ecf"],0)
        self.assertEqual(diagnose(temperatures,-1)["cold_label"],0)
        self.assertEqual(diagnose(np.array([[10.]*24,[-1.]*24,[-1.]*24]),0)["cold_label"],0)
        rng = np.random.default_rng(42)
        w,p = rng.normal(size=(9,81,8)),rng.normal(size=(9,321,3))
        refs = {"Train":(w[:,-24:],p[:,-96:]),"Cold-Val":(w[:3,-24:],p[:3,-96:])}
        report = quality(w,p,refs,0)
        self.assertEqual(report["ecf"]["valid"],0)
        self.assertIsNone(report["ecf"]["ratio"])
        self.assertEqual(report["references"]["Train"]["power"]["wasserstein"],[0]*3)
        self.assertGreater(report["references"]["Cold-Val"]["power"]["wasserstein"][0],0)
        forward = np.stack((w[:,-24:,0],np.full((9,24),-5.),np.full((9,24),-5.)),axis=1)
        self.assertEqual(quality(w,p,refs,0,forward)["ecf"]["cold"],9)

    def test_sealed_dates_guard(self):
        cfg = config()
        plan = index_plan(cfg)
        self.assertEqual(len(plan),334)
        self.assertEqual([r["date"] for r in plan if r["analysis_split"]=="Cold-Val"],
                         ["2022-11-28","2022-11-29","2022-11-30"])
        self.assertTrue(all(r["source_split"]=="Test" for r in plan if r["analysis_split"]=="Cold-Val"))
        self.assertTrue(any(r["source_split"]=="Test" and r["analysis_split"]=="Validation" for r in plan))
        self.assertEqual(plan[-1]["date"],"2022-11-30")
        self.assertEqual(sum(r["analysis_split"]=="Train" and r["label"]==1 for r in plan),9)
        with self.assertRaisesRegex(ValueError,"pinned"):
            read_authorized(cfg,[*plan,dict(date="2022-12-01",first_excel_row=1,split="Test")])

    def test_dual_resolution_and_tcn_causality(self):
        self.assertEqual(tuple(config()["seeds"]),SEEDS)
        torch.manual_seed(3407)
        models = [ForecastTCN().eval() for _ in range(3)]
        self.assertEqual(len({m.output.weight.data_ptr() for m in models}),3)
        self.assertGreaterEqual(RECEPTIVE_FIELD,288)
        x = torch.rand(2,288,15)
        y = x.clone()
        y[:,40:] += 100
        with torch.no_grad():
            torch.testing.assert_close(models[0].sequence(x)[:,:40],models[0].sequence(y)[:,:40])
        for length in L_VALUES:
            _,wt,p,w = fixture(length)
            for name,count in (("M0",641627),("M1",641964)):
                net = JointDenoiser(name)
                self.assertEqual(sum(v.numel() for v in net.parameters()),count)
                out = net(torch.randn(1,len(wt),8),torch.randn(1,len(p),3),torch.tensor([.5]))
                self.assertEqual(out[0].shape,(1,len(wt),8))
                self.assertEqual(out[1].shape,(1,len(p),3))

    def test_l_comparison_does_not_freeze_and_accepts_reviewed_length(self):
        report = {(length,seed,target):dict(cold={"n":0},
                    ordinary_daily_nmae={"a":1., "b":3. if length==4 else 2.})
                  for length in L_VALUES for seed in SEEDS for target in range(3)}
        result = compare_lengths(report)
        self.assertEqual(result["ordinary_minimum_reference_L"],16)
        self.assertNotIn("recommended_L",result)
        self.assertEqual(result["comparisons"]["4"]["paired_se"],.5)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            root = Path(name)
            scaler, selection, approval = [root/p for p in ("forecast_scaler.json","selection.json","approval.json")]
            write_json(scaler,{"fixture":True})
            write_json(selection,dict(result,identity=identity(),scaler_sha256=digest(scaler)))
            scope = dict(length=48,forecast_scaler_sha256=digest(scaler),selection_sha256=digest(selection))
            write_json(approval,dict(status="PENDING_JOINT_REVIEW",scope=scope,identity=identity()))
            with self.assertRaises(ValueError):
                freeze_selection(approval,selection)
            write_json(approval,dict(status="RESEARCHER_APPROVED_FREEZE_L",scope=scope,identity=identity()))
            self.assertEqual(freeze_selection(approval,selection),48)
            write_json(scaler,{"fixture":False})
            with self.assertRaisesRegex(ValueError,"scaler"):
                freeze_selection(approval,selection)

    def test_joint_noisy_epoch_is_component_independent(self):
        x = torch.zeros(4,25,8)
        y = torch.zeros(4,100,3)
        masks = x.isfinite(), y.isfinite()
        ids = torch.arange(4)
        a = shared_noisy_epoch(VE(),(x,y),masks,ids,3407,2)
        b = shared_noisy_epoch(VE(),(x,y),masks,ids,3407,2)
        for u,v in zip(a,b):
            for p,q in zip(u,v):
                self.assertTrue(torch.equal(p,q))
        known = torch.tensor([True,False,True,True])[a[0]]
        self.assertEqual(int(known.sum()),3)
        self.assertTrue(torch.equal(a[2][1][known],b[2][1][known]))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA fixture unavailable")
    def test_diffusion_components_share_prepared_fixture(self):
        split = np.array(["Train"]*263+["Validation"]*2+["Cold-Val"])
        labels = np.array([1]*9+[0]*252+[-1]*2+[0,-1,1])
        rng = np.random.default_rng(42)
        x = rng.normal(size=(len(split),25,8)).astype("float32")
        y = rng.normal(size=(len(split),100,3)).astype("float32")
        arrays = dict(x=x,y=y,mx=np.isfinite(x),my=np.isfinite(y),split=split,labels=labels)
        dev = SimpleNamespace(plan=[{"date":str(i),"label":int(label)} for i,label in enumerate(labels)])
        cfg = dict(config(),seed=42,length=4,epochs=1,validation_steps=[550],validation_repeats_per_step=1)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            root = Path(name)
            scaler,selection = root/"scaler.json",root/"selection.json"
            for f in (scaler,selection,root/"diffusion_samples.json"):
                write_json(f,{"fixture":True})
            for component, file in (("denoiser","M0"),("classifier","classifier")):
                args = SimpleNamespace(component=component,variant="M0",selection=selection,resume=False)
                run_model(args,cfg,arrays,root,dev,scaler)
                ckpt = root/f"{file}.best.pt"
                self.assertTrue(ckpt.is_file())
                before = digest(ckpt)
                run_model(args,cfg,arrays,root,dev,scaler)
                self.assertEqual(digest(ckpt),before)

    def test_approval_and_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            root = Path(name)
            write_json(root/"approval.json",dict(status="RESEARCHER_APPROVED_GENERATION",
                      identity=identity(),scope={"seed":42}))
            authorize(root/"approval.json","GENERATION",seed=42)
            with self.assertRaises(ValueError):
                authorize(root/"approval.json","GENERATION",seed=3407)
            with patch("identity.digest",side_effect=lambda p: "changed" if p.name=="augmentation_adapter.py" else digest(p)):
                with self.assertRaises(ValueError):
                    authorize(root/"approval.json","GENERATION",seed=42)
            save_checkpoint(root/"latest.pt",{"model":{"x":torch.ones(1)}},{"seed":42,"component":"wind"})
            with self.assertRaisesRegex(ValueError,"identity"):
                load_checkpoint(root/"latest.pt",{"seed":3407,"component":"wind"},"cpu")
            with (root/"latest.pt").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(ValueError,"digest"):
                load_checkpoint(root/"latest.pt",{"seed":42,"component":"wind"},"cpu")

    def test_augmentation_checks_guidance_and_frozen_selection(self):
        meta = dict(seed=3407,mode="formal",strength=5,variant="M0",
                    artifacts={"selection_sha256":"a","freeze_sha256":"b"})
        self.assertEqual(verify_augmentation_arm(meta,3407,"a","b"),("M0",5))
        for modified in (dict(meta,strength=0),dict(meta,seed=42)):
            with self.assertRaises(ValueError):
                verify_augmentation_arm(modified,3407,"a","b")
        with self.assertRaises(ValueError):
            verify_augmentation_arm(meta,3407,"a","changed")

    def test_generation_identity_quality_and_augmentation(self):
        scaler = dict(x_min=[0]*8,x_range=[1]*8,y_min=[0]*3,y_range=[1]*3)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            root = Path(name)
            model,c = OracleScore(),OracleClassifier()
            runs=[]
            for strength in (0,5):
                path=root/str(strength)
                generate(model,c,scaler,"cpu",225,42,strength,"M0",["2022-01-10"],
                         {"artifacts":{"fixture":"analytic"}},"fixture",path)
                meta,x,y,trace = load_generated(path,225)
                self.assertEqual(trace.shape,(4,1000,18))
                self.assertEqual(meta["records"][0]["target_day"],"2022-01-10")
                self.assertIsNone(meta["records"][0]["ecf_math_confirmed"])
                self.assertEqual(len(scenarios(meta,x,y,225,1)),9)
                self.assertEqual(sum(map(len,scenarios(meta,x,y,225,4))),3456)
                runs.append((meta,x,y))
            delta = paired(*runs[0],*runs[1])
            self.assertGreater(np.mean(delta["probability_delta"]),0)
            self.assertIsNone(delta["ecf_rate_delta"])
            with (root/"5"/"samples.npz").open("ab") as stream:
                stream.write(b"!")
            with self.assertRaisesRegex(ValueError,"identity"):
                load_generated(root/"5",225)

    def test_forecast_training_and_resume_on_fixture(self):
        _,_,p,w = fixture(4)
        real = synthetic_windows("2022-01-01",w,p,4,"fixture-real")
        synth = synthetic_windows("2022-01-02",w+1,p+1,4,"fixture-synthetic")
        train = TrainingWindows(real,[synth],0)
        scaler = ForecastScaler.fit(w[None],p[None],["Train"],"fixture")
        cfg = dict(config()["forecast"],epochs=1,batch_size=32,microbatch=16)
        binding = dict(seed=42,train_cold=["2022-01-01"],component="wind")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            path = Path(name)
            report = train_arm(path,binding,train,real,synth,scaler,cfg,torch.device("cpu"),False)
            self.assertEqual(report["ordinary"]["n"],96)
            self.assertEqual(report["support"]["synthetic"],96)
            reused = train_arm(path,binding,train,real,synth,scaler,cfg,torch.device("cpu"),False)
            self.assertEqual(report,reused)
            (path/"report.json").unlink()
            (path/"report.sha256.json").unlink()
            cfg["epochs"] = 2
            resumed = train_arm(path,binding,train,real,synth,scaler,cfg,torch.device("cpu"),True)
            self.assertTrue((path/"epoch_001.json").is_file())
            self.assertIn(resumed["best_epoch"],(0,1))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
