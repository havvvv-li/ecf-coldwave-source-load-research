import argparse
import hashlib
import json
import platform
import msvcrt
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from wcsl import M0, dsm, normal, rng, sample
from quality import evaluate

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
EXPORT = RUNS/"ESDF_ROOT_CAUSE_HANDOFF_20261108/06_NEXT_EXPERIMENT_ASSETS/TEMPERATURE_LOAD_VS_JOINT/CHIFENG_TRAIN_ORDINARY_VAL_NATIVE.npz"
SCALER = RUNS/"esdf_l96_abc/seed3407/diffusion_scaler.json"
DATA_SHA = "558b790a2bcd55ccc7151719022048b9a2f9c1f88ed1f4483d55f29b76b674fe"
SCALER_SHA = "b90b5ef4bed3e46526a06cd08861eb4a8eba501e49fdca62c567c87ff9bb4759"
OUTPUT = HERE/"formal_output"
VAL_NODES = (0,143,285,428,571,714,856,999)

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(file.read()).hexdigest()

def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def load():
    if digest(EXPORT) != DATA_SHA or any(digest(SCALER.parent.parent/f"seed{s}/diffusion_scaler.json") != SCALER_SHA for s in (3407,42)):
        raise ValueError("Frozen asset identity mismatch")
    with np.load(EXPORT,allow_pickle=False) as data:
        dates = data["dates"].astype("datetime64[D]")
        split = data["split"]
        labels = data["labels"]
        train = np.flatnonzero(split=="Train")
        val = np.flatnonzero(split=="Validation")
        expected = np.arange(np.datetime64("2022-01-01"),np.datetime64("2022-11-28"))
        if not np.array_equal(dates,expected) or not np.array_equal(train,np.arange(263)) or not np.array_equal(val,np.arange(263,331)):
            raise ValueError("Unexpected development-only dates or partition")
        cold = train[labels[train]==1]
        if len(cold)!=9 or (labels[train]==0).sum()!=252:
            raise ValueError("Unexpected B2 Train counts")
        x,y = data["weather_hourly"],data["power_15min"]
        for values,key,period,n,c in ((x,"weather_times",60,24,8),(y,"power_times",15,96,3)):
            if values.shape!=(331,n,c) or not np.isfinite(values).all():
                raise ValueError(f"Invalid daily support: {key}")
            target = dates[:,None].astype("datetime64[m]")+np.arange(n)*np.timedelta64(period,"m")
            if not np.array_equal(data[key].astype("datetime64[m]"),target):
                raise ValueError(f"Daily timestamp mismatch: {key}")
    return dates,train,val,cold,x,y,json.loads(SCALER.read_text(encoding="utf-8"))

def identity():
    return {"assets":{"dev":digest(EXPORT),"scaler":digest(SCALER)},
            "code":{n:digest(HERE/n) for n in ("wcsl.py","run.py","quality.py","INPUT_PROVENANCE.csv","START_WCSL_M0.ps1","config.json","WCSL_M0_REVISED_TASKBOOK.md")},
            "runtime":{"python":platform.python_version(),"torch":torch.__version__,"cuda":torch.version.cuda,"numpy":np.__version__},
            "scope":{"classifier_enabled":False,"guidance_mode":"none","guidance_lambda":0,"arms":["T1","W8"],"seeds":[3407,42],"fit_count":4,"cold_draws":36,"val_draws":272,
                     "output":str(OUTPUT),"input_partitions":["Train","Ordinary Val"],"val_nodes":list(VAL_NODES),"validation_seed_offset":70000,"checkpoint_unit":"completed epoch","generation_days_per_batch":4}}

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def atomic_save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)

@contextmanager
def run_lock():
    # Lock lives outside the result tree and is released by the OS on process exit.
    with (HERE/".formal.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

def validation_bank(y,val,seed):
    g = rng(y.device,seed+70000)
    return torch.stack([normal(y[val],g) for _ in VAL_NODES])

@torch.no_grad()
def validate(model,x,y,arm,val,noise):
    rows = []
    for node,eps in zip(VAL_NODES,noise):
        sums = y.new_zeros(3)
        counts = torch.zeros(3,device=y.device,dtype=torch.long)
        for ids,e in zip(val.split(32),eps.split(32)):
            times = torch.full((len(ids),),node,device=y.device,dtype=torch.long)
            a,b = dsm(model,x[ids],y[ids],arm,times,e,channel_stats=True)
            sums += a
            counts += b
        rows.append(sums/counts)
    values = torch.stack(rows).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite validation DSM")
    return float(values.mean(dtype=np.float64)), values.tolist()

def verify_files(root, files):
    if not files or any(digest(root/name)!=sha for name,sha in files.items()):
        raise ValueError(f"Invalid artifact SHA256 at {root}")

def fit(folder,arm,seed,x,y,train,val,binding,*,epochs=800,stop_after=None):
    torch.manual_seed(seed)
    model = M0().to(x.device)
    completed = folder/"TRAIN_COMPLETE.json"
    state_path = folder/"train_state.pt"
    if completed.exists():
        receipt = read(completed)
        if receipt["binding"]!=binding or set(receipt["files"])!={"best.pt","history.json"}:
            raise ValueError("Training receipt identity mismatch")
        verify_files(folder,receipt["files"])
        model.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
        return model.eval()
    opt = torch.optim.Adam(model.parameters(),lr=1e-4)
    noise = validation_bank(y,val,seed)
    noise_sha = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
    best,stale,history,best_state,best_epoch = float("inf"),0,[],None,0
    if state_path.exists():
        saved = torch.load(state_path,map_location="cpu",weights_only=True)
        if saved["binding"]!=binding or saved["validation_sha256"]!=noise_sha:
            raise ValueError("Training resume identity mismatch")
        if saved["next_epoch"]!=len(saved["history"]) or saved["next_seed"]!=seed+saved["next_epoch"]:
            raise ValueError("Training resume random stream mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if x.is_cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"],device=x.device)
        best,stale,history,best_state,best_epoch = (saved[k] for k in ("best","stale","history","best_state","best_epoch"))
    for epoch in range(len(history),epochs):
        if stale>=150:
            break
        g = rng(x.device,seed+epoch)
        ids = train[torch.randperm(len(train),device=x.device,generator=g)]
        it = torch.randint(1000,(len(ids),),device=x.device,generator=g)
        eps = normal(y[ids],g)
        model.train()
        losses = []
        for j in range(0,len(ids),32):
            sl = slice(j,j+32)
            ix = ids[sl]
            opt.zero_grad(set_to_none=True)
            loss = dsm(model,x[ix],y[ix],arm,it[sl],eps[sl])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            opt.step()
            losses.append(loss.detach()*len(ix))
        model.eval()
        valid,channels = validate(model,x,y,arm,val,noise)
        history.append({"epoch":epoch+1,"train":float(torch.stack(losses).sum())/len(train),"val":valid,
                        "val_dsm_node_by_channel":channels})
        if valid < best:
            best,stale,best_epoch = valid,0,epoch+1
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        atomic_save(state_path,{"binding":binding,"model":model.state_dict(),"optimizer":opt.state_dict(),
                    "next_epoch":epoch+1,"next_seed":seed+epoch+1,"validation_sha256":noise_sha,
                    "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(x.device) if x.is_cuda else None,
                    "best":best,"stale":stale,"history":history,"best_state":best_state,"best_epoch":best_epoch})
        if stop_after==epoch+1:
            return None
    atomic_save(folder/"best.pt",best_state)
    write(folder/"history.json",history)
    write(completed,{"binding":binding,"best_epoch":best_epoch,"epochs":len(history),"validation_sha256":noise_sha,
                     "nodes":list(VAL_NODES),"channels":["wind","pv","load"],
                     "files":{n:digest(folder/n) for n in ("best.pt","history.json")}})
    model.load_state_dict(best_state)
    return model.eval()

def generate_batch(folder, binding, date_list, seed, produce):
    expected = {"binding":binding,"dates":date_list,"seed":seed,"shape":[len(date_list),4,96,3]}
    if not folder.exists():
        pending = folder.with_suffix(".partial")
        pending.mkdir(exist_ok=True)
        values,initial = produce()
        if list(values.shape)!=expected["shape"] or not np.isfinite(values).all():
            raise ValueError("Invalid generated batch")
        np.save(pending/"normalized.npy",values,allow_pickle=False)
        write(pending/"COMPLETE.json",{**expected,"initial_sha256":initial,"sha256":digest(pending/"normalized.npy")})
        pending.rename(folder)
    record = read(folder/"COMPLETE.json")
    if any(record[k]!=v for k,v in expected.items()) or record["sha256"]!=digest(folder/"normalized.npy"):
        raise ValueError("Generation receipt mismatch")
    values = np.load(folder/"normalized.npy",allow_pickle=False)
    initial = record["initial_sha256"]
    if list(values.shape)!=expected["shape"] or not np.isfinite(values).all() or len(bytes.fromhex(initial))!=32:
        raise ValueError("Invalid persisted generation batch")
    return values,{"seed":seed,"initial_sha256":initial,"dates":date_list}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["preflight","template","formal"])
    p.add_argument("--approval",type=Path)
    a = p.parse_args()
    if a.mode=="formal":
        if a.approval is None:
            p.error("Explicit researcher approval required")
        expected = {"status":"WCSL_M0_RESEARCHER_APPROVED","identity":identity()}
        if json.loads(a.approval.read_text(encoding="utf-8-sig"))!=expected:
            raise PermissionError("Approval does not match frozen identity")
    dates,train,val,cold,xraw,yraw,scaler = load()
    x = (xraw-np.array(scaler["x_min"]))/np.array(scaler["x_range"])
    y = (yraw-np.array(scaler["y_min"]))/np.array(scaler["y_range"])
    if a.mode=="preflight":
        print(json.dumps({"train":len(train),"ordinary_val":len(val),"cold":dates[cold].astype(str).tolist(),
                          "train_outside_weather":((x[train]<-1e-8)|(x[train]>1+1e-8)).sum(axis=(0,1)).tolist(),
                          "train_outside_power":((y[train]<-1e-8)|(y[train]>1+1e-8)).sum(axis=(0,1)).tolist(),
                          "identity":identity()},indent=2))
        return
    if a.mode=="template":
        write(HERE/"TRAINING_APPROVAL_PENDING.json",{"status":"PENDING_JOINT_REVIEW","identity":identity()})
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x,y = [torch.as_tensor(v,device="cuda",dtype=torch.float32) for v in (x,y)]
    ti,vi = [torch.as_tensor(i,device="cuda") for i in (train,val)]
    with run_lock():
        execute(expected,dates,train,val,cold,xraw,yraw,scaler,x,y,ti,vi)

def result_files():
    return {str(p.relative_to(OUTPUT)):p for p in OUTPUT.rglob("*")
            if p.is_file() and p not in (OUTPUT/"COMPLETE.json",OUTPUT/"COMPLETE.tmp")}

def execute(expected,dates,train,val,cold,xraw,yraw,scaler,x,y,ti,vi):
    run_id = OUTPUT/"RUN_IDENTITY.json"
    if OUTPUT.exists():
        if not run_id.is_file() or read(run_id)!=expected:
            raise ValueError("Output root belongs to a different or unrecognized run")
    else:
        pending = OUTPUT.with_suffix(".partial")
        pending.mkdir(exist_ok=True)
        write(pending/"RUN_IDENTITY.json",expected)
        pending.rename(OUTPUT)
    if (OUTPUT/"COMPLETE.json").exists():
        files = read(OUTPUT/"COMPLETE.json")
        if set(files)!=set(result_files()):
            raise ValueError("Final receipt does not match output inventory")
        verify_files(OUTPUT,files)
        return
    run_sha = digest(run_id)
    for seed in (3407,42):
        for arm in ("T1","W8"):
            folder = OUTPUT/f"{arm}_{seed}"
            folder.mkdir(exist_ok=True)
            binding = {"run_sha256":run_sha,"arm":arm,"seed":seed}
            model = fit(folder,arm,seed,x,y,ti,vi,binding)
            model_sha = digest(folder/"best.pt")
            for group,ids,offset in (("ordinary_val",val,100000),("train_cold",cold,200000)):
                group_binding = {**binding,"best_sha256":model_sha,"group":group}
                done = folder/f"{group}_COMPLETE.json"
                group_files = {f"{group}{suffix}" for suffix in (".npz","_streams.json","_quality.json")}
                if done.exists():
                    receipt = read(done)
                    if receipt["binding"]!=group_binding or receipt["count"]!=len(ids)*4 or set(receipt["files"])!=group_files:
                        raise ValueError("Generation group receipt mismatch")
                    verify_files(folder,receipt["files"])
                    continue
                pieces,stream = [],[]
                batches = folder/f"{group}_batches"
                batches.mkdir(exist_ok=True)
                for i in range(0,len(ids),4):
                    batch = ids[i:i+4]
                    noise_seed = seed+offset+i
                    def produce():
                        z,sha = sample(model,x[batch].repeat_interleave(4,dim=0),arm,noise_seed)
                        return z.cpu().numpy().reshape(-1,4,96,3),sha
                    values,record = generate_batch(batches/f"{i:03}",group_binding,
                                                    dates[batch].astype(str).tolist(),noise_seed,produce)
                    pieces.append(values)
                    stream.append(record)
                z = np.concatenate(pieces)
                lo,span = np.array(scaler["y_min"]),np.array(scaler["y_range"])
                raw = z*span+lo
                clipped = np.clip(z,0,1)*span+lo
                np.savez_compressed(folder/f"{group}.npz",normalized=z,raw=raw,clipped=clipped,
                                    dates=dates[ids],draw=np.arange(4),weather=xraw[ids])
                write(folder/f"{group}_streams.json",stream)
                write(folder/f"{group}_quality.json",evaluate(raw,clipped,yraw[ids],xraw[ids],yraw[train],lo,span))
                write(done,{"binding":group_binding,"count":len(z)*4,"files":{n:digest(folder/n) for n in sorted(group_files)}})
    paired = {}
    for seed in (3407,42):
        for group in ("ordinary_val","train_cold"):
            left,right = [OUTPUT/f"{arm}_{seed}" for arm in ("T1","W8")]
            streams = [json.loads((d/f"{group}_streams.json").read_text()) for d in (left,right)]
            if streams[0]!=streams[1]:
                raise ValueError("Unpaired sampling streams")
            a,b = [json.loads((d/f"{group}_quality.json").read_text()) for d in (left,right)]
            paired[f"{seed}_{group}"] = {
                view: {"delta_joint_sliced_w1":b[view]["joint_sliced_w1"]-a[view]["joint_sliced_w1"],
                       "daywise_delta_w1":(np.array(b[view]["within_day_w1"])-a[view]["within_day_w1"]).tolist(),
                       "mean_daywise_delta_w1":(np.array(b[view]["within_day_w1"])-a[view]["within_day_w1"]).mean(0).tolist()}
                for view in ("raw","clipped")}
    write(OUTPUT/"PAIRED_COMPARISON.json",paired)
    write(OUTPUT/"COMPLETE.json",{name:digest(p) for name,p in result_files().items()})

if __name__=="__main__":
    main()

