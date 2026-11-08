"""Approved serial A+B+C runner. The D entry is intentionally absent."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import tempfile
import time
import numpy as np

from augmentation_adapter import load_generated
from data import config,digest
from evaluate_synthetic import evaluate_grid
from generate import generate,generation_scope,load_models
from identity import abc_scope,authorize,identity,load_checkpoint,read_json,write_json
from pipeline_data import Development
from train import checkpoint_binding,execute


@contextmanager
def exclusive(root):
    import msvcrt
    with (root/".abc.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def seal(path,value):
    if path.exists():
        if read_json(path)!=value:
            raise ValueError(f"Immutable receipt mismatch: {path.name}")
    else:
        if path.with_name(path.name+".tmp").exists():
            raise ValueError(f"Incomplete receipt: {path.name}")
        write_json(path,value)


class Backend:
    def __init__(self,root,approval,scope,resume):
        self.root,self.approval,self.scope,self.resume=root,approval,scope,resume
        self.length=scope["setup"]["length"]
        self._dev=None
        self._prepared={}
        self._models=None
        self._model_key=None

    @property
    def dev(self):
        if self._dev is None:
            self._dev=Development()
        return self._dev

    def run(self,seed):
        return self.root/f"seed{seed}"

    def train(self,seed,name):
        execute(SimpleNamespace(run=self.run(seed),seed=seed,variant=name,freeze=self.approval,
            component="classifier" if name=="classifier" else "denoiser",resume=self.resume),self.length,self.dev,self._prepared)

    def training_receipt(self,seed):
        run=self.run(seed)
        cfg=dict(config(),seed=seed,length=self.length)
        scaler=run/"diffusion_scaler.json"
        cv=run/"classifier_internal_validation.json"
        sample=run/"diffusion_samples.json"
        paths=[sample,scaler,cv]
        for p in (scaler,cv):
            side=p.with_suffix(".sha256.json")
            if read_json(side)!=digest(p):
                raise ValueError(f"Bad stage A digest: {p.name}")
            paths.append(side)
        if (read_json(scaler)["fit_scope"]!="real_Train_only" or
                read_json(sample)["length"]!=self.length or
                read_json(scaler)["manifest_sha256"]!=read_json(sample)["daily_manifest_sha256"]):
            raise ValueError("Scaler or sample manifest mismatch")
        validated=read_json(cv)
        if validated["binding"]!=checkpoint_binding(cfg,"classifier-validation",scaler,self.approval):
            raise ValueError("Classifier selection provenance differs")
        epochs=validated["selected_epochs"]
        if epochs not in cfg["classifier_epoch_candidates"]:
            raise ValueError("Classifier epoch horizon differs")
        for name in ("M0","M1","classifier"):
            binding=checkpoint_binding(cfg,name,scaler,self.approval)
            best,latest=(run/f"{name}.{key}.pt" for key in ("best","latest"))
            state=load_checkpoint(latest,binding,"cpu")
            if name=="classifier":
                done=state["epoch"]+1==epochs
            else:
                done=state["epoch"]+1==cfg["epochs"] or state["stale"]>=cfg["patience"]
            if not done:
                raise ValueError("Stage A checkpoint is not complete")
            chosen=load_checkpoint(best,binding,"cpu")
            if chosen["epoch"]>state["epoch"] or chosen["best"]!=state["best"]:
                raise ValueError("Best/latest mismatch")
            paths.extend((best,latest,best.with_suffix(".sha256.json"),latest.with_suffix(".sha256.json")))
        return {p.name:digest(p) for p in paths}

    def arm_scope(self,key):
        v,s,g=key
        return generation_scope(self.run(s),v,s,g,self.length,self.approval)

    def generate(self,key,path):
        variant,seed,strength=key
        if self._model_key!=(variant,seed):
            self.release()
            self._models=load_models(self.run(seed),variant,seed,self.length,self.approval)
            self._model_key=(variant,seed)
        model,classifier,scaler,days=self._models
        generate(model,classifier,scaler,"cuda",self.length,seed,strength,variant,days,
                 self.arm_scope(key),"formal",path)

    def release(self):
        self._models=None
        self._model_key=None

    def quality(self,keys,paths,out,chain):
        evaluate_grid(out,keys,paths,self.length,digest(self.approval),dev=self.dev,chain=chain)


def arm_id(key):
    v,s,g=key
    return f"{v}-{s}-g{g}"


def arm_receipt(path,scope):
    meta,x,y,trace=load_generated(path,scope["length"])
    if (meta["mode"]!="formal" or meta["artifacts"]!=scope or
            any(meta[k]!=scope[k] for k in ("seed","variant","strength","length"))):
        raise ValueError(f"Generation identity mismatch: {path.name}")
    arrays=[(x,(36,48,8)),(y,(36,192,3)),(trace,(4,1000,18))]
    with np.load(path/"samples.npz",allow_pickle=False) as d:
        initial=d["x_initial"],d["y_initial"]
        arrays.extend(zip(initial,((36,48,8),(36,192,3))))
        for k,n,shape in (("x",24,(36,48,8)),("y",96,(36,192,3))):
            arrays.append((d[f"{k}_clipped"],shape))
            for form in ("raw","clipped"):
                if not np.array_equal(d[f"{k}_target_{form}"],d[f"{k}_{form}"][:,-n:]):
                    raise ValueError("Target-day array differs from joint suffix")
    if any(a.shape!=shape or not np.isfinite(a).all() for a,shape in arrays):
        raise ValueError("Generated shape or finite-value check failed")
    noise=meta["initial_noise_sha256"]
    pairs=[r["paired_id"] for r in meta["records"]]
    if len(noise)!=4 or any(len(h)!=64 or any(c not in "0123456789abcdef" for c in h) for h in noise):
        raise ValueError("Missing initial-noise hashes")
    for i,h in enumerate(noise):
        state_hash=hashlib.sha256()
        for block in initial:
            state_hash.update(block[9*i:9*(i+1)].tobytes())
        if state_hash.hexdigest()!=h:
            raise ValueError("Initial state content differs from its recorded digest")
    if pairs!=[f'L96-{scope["seed"]}-{i:02d}' for i in range(36)]:
        raise ValueError("Invalid paired sample order")
    return dict(scope=scope,manifest_sha256=digest(path/"samples.json"),
                samples_sha256=meta["samples_sha256"],noise=noise,pairs=pairs)


def run(root,approval,resume=False,backend_factory=Backend):
    root=Path(root).resolve()
    approval=Path(approval).resolve()
    scope=abc_scope(root)
    authorize(approval,"ESDF_ABC_PIPELINE",**scope)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root):
        existing=set(p.name for p in root.iterdir())-{".abc.lock"}
        if existing and not resume:
            raise FileExistsError("Existing ABC output requires --resume")
        if existing and "RUN_IDENTITY.json" not in existing:
            raise ValueError("Unbound ABC output directory")
        seal(root/"RUN_IDENTITY.json",dict(scope=scope,identity=identity(),approval_sha256=digest(approval)))
        backend=backend_factory(root,approval,scope,resume)
        return run_stages(root,scope,backend)


def run_stages(root,scope,backend):
    def timed(stage,unit,fn):
        start=time.perf_counter()
        try:
            value=fn()
        except Exception as err:
            log(stage,unit,"FAILED",start,error=type(err).__name__)
            raise
        log(stage,unit,"CHECKED",start)
        return value

    def log(stage,unit,status,start,**more):
        with (root/"TIMINGS.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(dict(stage=stage,unit=unit,status=status,
                seconds=time.perf_counter()-start,**more))+"\n")

    seeds=scope["setup"]["seeds"]
    variants=scope["variants"]
    a={}
    for seed in seeds:
        receipt=root/f"A-seed{seed}.json"
        if not receipt.exists():
            for name in (*variants,"classifier"):
                timed("A",f"{seed}-{name}",lambda:backend.train(seed,name))
        a[str(seed)]=timed("A",f"{seed}-verify",lambda:backend.training_receipt(seed))
        seal(receipt,a[str(seed)])
    seal(root/"A_ARTIFACTS.json",a)
    a_hash=digest(root/"A_ARTIFACTS.json")

    keys=[(v,s,g) for v in variants for s in seeds for g in scope["guidance"]]
    gen=root/"generated"
    gen.mkdir(exist_ok=True)
    paths=[gen/arm_id(k) for k in keys]
    b={}
    pair_reference={}
    for key,path in zip(keys,paths):
        def prepare():
            arm=backend.arm_scope(key)
            if any(a[str(key[1])].get(n)!=h for n,h in arm["artifacts"].items()):
                raise ValueError("Stage B source differs from sealed stage A")
            if not path.exists():
                if (root/f"B-{arm_id(key)}.json").exists() or (root/"B_ARTIFACTS.json").exists():
                    raise ValueError("Sealed stage B output is missing")
                with tempfile.TemporaryDirectory(prefix=".B-attempt-",dir=root) as scratch:
                    temp=Path(scratch)/path.name
                    backend.generate(key,temp)
                    arm_receipt(temp,arm)
                    temp.rename(path)
            return arm_receipt(path,arm)
        record=timed("B",arm_id(key),prepare)
        signature=(record["noise"],record["pairs"])
        if pair_reference.setdefault(key[1],signature)!=signature:
            raise ValueError("Unpaired initial noise or sample order")
        seal(root/f"B-{arm_id(key)}.json",dict(stage_a_sha256=a_hash,**record))
        b[arm_id(key)]=record
    backend.release()
    seal(root/"B_ARTIFACTS.json",dict(stage_a_sha256=a_hash,arms=b))

    chain=dict(run_identity_sha256=digest(root/"RUN_IDENTITY.json"),stage_a_sha256=a_hash,
               stage_b_sha256=digest(root/"B_ARTIFACTS.json"),
               manifests=[b[arm_id(k)]["manifest_sha256"] for k in keys])
    quality=root/"quality"
    def finish():
        if not quality.exists():
            if (root/"C_COMPLETE.json").exists():
                raise ValueError("Sealed stage C output is missing")
            with tempfile.TemporaryDirectory(prefix=".C-attempt-",dir=root) as scratch:
                folder=Path(scratch)/"quality"
                folder.mkdir()
                out=folder/"quality.json"
                backend.quality(keys,paths,out,chain)
                validate_quality(out,chain,keys)
                seal(folder/"C_ARTIFACTS.json",dict(chain=chain,quality_sha256=digest(out)))
                folder.rename(quality)
        out=quality/"quality.json"
        validate_quality(out,chain,keys)
        if read_json(quality/"C_ARTIFACTS.json")!=dict(chain=chain,quality_sha256=digest(out)):
            raise ValueError("Quality artifact receipt differs")
        seal(root/"C_COMPLETE.json",dict(chain=chain,quality_sha256=digest(out)))
        return out
    return timed("C","grid",finish)


def validate_quality(out,chain,keys):
    report=read_json(out)
    if (report["identity"]!=identity() or report["abc_chain"]!=chain or
            set(report["arms"])!={arm_id(k) for k in keys}):
        raise ValueError("Incomplete quality report or identity mismatch")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--approval",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    print(run(a.root,a.approval,a.resume))
