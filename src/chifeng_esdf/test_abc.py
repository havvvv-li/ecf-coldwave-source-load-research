"""Exercise actual approval, receipt, publication and resume logic with synthetic data."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from acceptance import OracleScore,OracleClassifier
from generate import generate
from data import digest,config,index_plan,read_authorized
from identity import abc_scope,identity,write_json,read_json
from run_abc import arm_id,arm_receipt,run


class Fixture:
    def __init__(self):
        self.calls=[]
        self.fail=None

    def factory(self,root,approval,scope,resume):
        self.root=root
        self.approval=approval
        return self

    def train(self,seed,name):
        p=self.root/f"{seed}-{name}.fit"
        if not p.exists():
            self.calls.append(("A",seed,name))
            p.write_text(f"{seed}:{name}")

    def training_receipt(self,seed):
        return {f"{name}.pt":digest(self.root/f"{seed}-{name}.fit")
                for name in ("M0","M1","classifier")}

    def arm_scope(self,key):
        v,s,g=key
        return dict(variant=v,seed=s,strength=g,length=96,count=36,
            freeze_sha256=digest(self.approval),artifacts=self.training_receipt(s))

    def generate(self,key,path):
        if key==self.fail:
            raise RuntimeError("injected interruption")
        v,s,g=key
        self.calls.append(("B",key))
        path.mkdir()
        x=np.full((36,48,8),g,dtype=np.float32)
        y=np.full((36,192,3),g,dtype=np.float32)
        z=np.zeros((4,1000,18),dtype=np.float32)
        arrays={}
        for form in ("raw","clipped"):
            arrays.update({f"x_{form}":x,f"y_{form}":y,f"x_target_{form}":x[:,-24:],f"y_target_{form}":y[:,-96:]})
        xi=np.full_like(x,s)
        yi=np.full_like(y,s)
        np.savez_compressed(path/"samples.npz",pc_trace=z,x_initial=xi,y_initial=yi,**arrays)
        h=hashlib.sha256(xi[:9].tobytes()+yi[:9].tobytes()).hexdigest()
        records=[dict(id=f"{v}-{s}-{g}-{i}",paired_id=f"L96-{s}-{i:02d}",order=i) for i in range(36)]
        write_json(path/"samples.json",dict(mode="formal",variant=v,seed=s,strength=g,length=96,
            identity=identity(),records=records,initial_noise_sha256=[h]*4,artifacts=self.arm_scope(key),
            samples_sha256=digest(path/"samples.npz")))
        write_json(path/"samples.sha256.json",digest(path/"samples.json"))

    def release(self):
        pass

    def quality(self,keys,paths,out,chain):
        self.calls.append(("C",))
        self.assert_manifests(chain,paths)
        write_json(out,dict(identity=identity(),abc_chain=chain,arms={arm_id(k):{} for k in keys}))

    def assert_manifests(self,chain,paths):
        assert chain["manifests"]==[digest(p/"samples.json") for p in paths]


class ABC(unittest.TestCase):
    def test_approval_resume_chain_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            p=Path(tmp);root=p/"run";approval=p/"approval.json"
            scope=abc_scope(root); fixture=Fixture()
            record=dict(status="PENDING_JOINT_REVIEW",identity=identity(),scope=scope)
            write_json(approval,record)
            with self.assertRaisesRegex(ValueError,"approval"):
                run(root,approval,backend_factory=fixture.factory)
            self.assertFalse(root.exists())
            record["status"]="RESEARCHER_APPROVED_ESDF_ABC_PIPELINE"
            write_json(approval,dict(record,scope=dict(scope,stages=["A","B","C","D"])))
            with self.assertRaisesRegex(ValueError,"approval"):
                run(root,approval,backend_factory=fixture.factory)
            write_json(approval,record)
            with self.assertRaisesRegex(ValueError,"approval"):
                run(p/"other",approval,backend_factory=fixture.factory)
            fixture.fail=("M0",3407,5)
            with self.assertRaisesRegex(RuntimeError,"interruption"):
                run(root,approval,backend_factory=fixture.factory)
            self.assertEqual([c[0] for c in fixture.calls],["A"]*6+["B"])
            fixture.fail=None
            report=run(root,approval,resume=True,backend_factory=fixture.factory)
            self.assertEqual([c[0] for c in fixture.calls],["A"]*6+["B"]*12+["C"])
            snapshot=digest(report)
            self.assertEqual(len(read_json(root/"B_ARTIFACTS.json")["arms"]),12)
            with self.assertRaises(FileExistsError):
                run(root,approval,backend_factory=fixture.factory)
            self.assertEqual(run(root,approval,True,fixture.factory),report)
            self.assertEqual(digest(report),snapshot)
            self.assertEqual(len(fixture.calls),19)
            a=root/"generated/M0-3407-g0/samples.npz"
            a.rename(a.with_suffix(".missing"))
            with self.assertRaises(FileNotFoundError):
                run(root,approval,True,fixture.factory)
            self.assertEqual(len(fixture.calls),19)

    def test_actual_generation_writer_retains_initial_and_target_arrays(self):
        def synthetic_sample(model,cls,schedule,batch,seed,strength,**kwargs):
            state=tuple(torch.randn((batch,*shape),generator=kwargs["generator"]) for shape in kwargs["shapes"])
            kwargs["initial_observer"](state)
            return state,torch.zeros((1000,18))
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            p=Path(d)/"arm"
            scaler=dict(x_min=[0]*8,x_range=[1]*8,y_min=[0]*3,y_range=[1]*3)
            scope=dict(seed=42,variant="M0",strength=5,length=96)
            with patch("generate.sample",side_effect=synthetic_sample):
                generate(OracleScore(),OracleClassifier(),scaler,"cpu",96,42,5,"M0",["2022-01-10"],
                         scope,"formal",p)
            self.assertEqual(len(arm_receipt(p,scope)["noise"]),4)

    def test_sealed_input_rejected_before_workbook(self):
        plan=index_plan(config())
        self.assertEqual(plan[-1]["date"],"2022-11-30")
        with patch("data.ZipFile",side_effect=AssertionError("Workbook should not open")):
            with self.assertRaises(ValueError):
                read_authorized(config(),[*plan,dict(date="2022-12-01")])


if __name__=="__main__":
    unittest.main(verbosity=2)
