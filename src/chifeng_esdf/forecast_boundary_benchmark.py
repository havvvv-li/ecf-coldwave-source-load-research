"""Authorized preparation timings and paired synthetic-only forecasting benchmark."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
import torch
from torch.nn import functional as F
from augmentation_adapter import TrainingWindows
from device_windows import DeviceWindows
from forecast_model import ForecastTCN
from forecast_scaler import ForecastScaler
from forecast_evaluate import metrics
from identity import save_checkpoint
from pipeline_data import Development
from weather_alignment import L_VALUES
from window_builder import Windows, Timeline


def clock(fn):
    a=time.perf_counter()
    result=fn()
    return result,time.perf_counter()-a


def trial(dataset, validation, scaler, device, optimized):
    torch.manual_seed(3407)
    model=ForecastTCN().to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    ids=np.random.default_rng(3407).permutation(len(dataset))[:128]
    phases={}
    cpu={}
    def phase(name,fn):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        t=time.perf_counter()
        a.record()
        value=fn()
        b.record()
        phases.setdefault(name,[]).append((a,b))
        cpu[name]=cpu.get(name,0)+time.perf_counter()-t
        return value
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start,process=time.perf_counter(),time.process_time()
    cached=DeviceWindows(dataset.windows,dataset.rows,scaler,0,device) if optimized else None
    torch.cuda.synchronize()
    setup=time.perf_counter()-start
    start=time.perf_counter()
    if optimized:
        order=phase("h2d",lambda:torch.from_numpy(ids).to(device))
        x,y=phase("gather",lambda:cached.batch(order))
    outputs,losses=[],[]
    for i in range(0,128,32):
        if optimized:
            x0,y0=x[i:i+32],y[i:i+32]
        else:
            (x0,y0,_),elapsed=clock(lambda:dataset.batch(ids[i:i+32],scaler))
            cpu["numpy_batch"]=cpu.get("numpy_batch",0)+elapsed
            x0,y0=phase("h2d",lambda:(torch.from_numpy(x0).to(device),torch.from_numpy(y0).to(device)))
        out=phase("forward",lambda:model(x0))
        loss=F.mse_loss(out,y0,reduction="sum")/128
        phase("backward",loss.backward)
        outputs.append(out.detach())
        losses.append(loss.detach())
        if not optimized:
            assert loss.isfinite()
            loss.item()
    phase("clip",lambda:torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    phase("optimizer",optim.step)
    torch.cuda.synchronize()
    train_wall=time.perf_counter()-start
    model.eval()
    start=time.perf_counter()
    val_rows=np.arange(512)
    cached_val=DeviceWindows([validation],[val_rows],scaler,0,device) if optimized else None
    torch.cuda.synchronize()
    val_setup=time.perf_counter()-start
    start=time.perf_counter()
    with torch.no_grad():
        preds=[]
        for i in range(0,512,128):
            if optimized:
                batch=cached_val.validation_batch(i,i+128)
                preds.append(model(batch))
            else:
                batch,_=validation.batch(val_rows[i:i+128],scaler,0)
                preds.append(model(torch.from_numpy(batch).to(device)).cpu())
        pred=scaler.inverse(torch.cat(preds).cpu().numpy(),0)
        actual=validation.power[validation.index[val_rows],0]
        scores=metrics(actual,pred)
    val_wall=time.perf_counter()-start
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
        path=Path(folder)/"latest.pt"
        _,ckpt=clock(lambda:save_checkpoint(path,dict(model=model.state_dict(),optimizer=optim.state_dict()),{"synthetic":True}))
        size=path.stat().st_size
    stats=dict(training_batch_wall_s=train_wall,validation_512_wall_s=val_wall,
        setup_wall_s=setup,validation_setup_wall_s=val_setup,checkpoint_hash_write_wall_s=ckpt,
        checkpoint_bytes=size,cpu_process_s=time.process_time()-process,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        cpu_stage_wall_s=cpu,cuda_event_stage_s={k:sum(a.elapsed_time(b) for a,b in v)/1000 for k,v in phases.items()},
        val_mae=scores["mae"])
    values=(torch.cat(outputs).cpu(),torch.stack(losses).cpu(),torch.cat([p.grad.flatten() for p in model.parameters()]).cpu(),
            torch.cat([p.detach().flatten() for p in model.parameters()]).cpu(),torch.from_numpy(pred))
    return stats,values


def main():
    total_start, cpu_start = time.perf_counter(), time.process_time()
    dev,read=clock(Development)
    timeline_args=(dev.pt,dev.power.reshape(-1,3),dev.wt,dev.weather.reshape(-1,8))
    _,feat=clock(lambda:Timeline(*timeline_args))
    scaler,fit=clock(lambda:ForecastScaler.fit(dev.weather,dev.power,dev.split,dev.manifest_sha256))
    _,scale=clock(lambda:scaler.features(dev.timeline.features))
    index={str(n):clock(lambda:[dev.windows(n,g) for g in ("Train","Validation","Cold-Val")])[1] for n in L_VALUES}
    rng=np.random.default_rng(3407)
    pt=np.datetime64("2022-01-01","m")+np.arange(1024)*np.timedelta64(15,"m")
    wt=pt[::4].astype("datetime64[h]")
    p=rng.normal(size=(1024,3)).astype("float32")
    w=rng.normal(size=(256,8)).astype("float32")
    scaler=ForecastScaler.fit(w[None],p[None],["Train"],"synthetic")
    dev_stats=dict(development_read_including_first_features_s=read,feature_rebuild_s=feat,
        train_scaler_fit_s=fit,scale_timeline_s=scale,index_wall_s=index)
    report=dict(device=torch.cuda.get_device_name(),ram_note="process peak sampled at end on Windows",
                free_disk_bytes=shutil.disk_usage(Path.cwd()).free,development=dev_stats,lengths={},
                tolerances=dict(rtol=1e-5,atol=1e-6))
    monitor = subprocess.Popen(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits","-lms","250"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        text=True,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        run_trials(pt,p,wt,w,scaler,report)
    finally:
        monitor.terminate()
        samples,_=monitor.communicate(timeout=5)
    readings=[[int(v.strip()) for v in line.split(",")] for line in samples.splitlines()
              if all(v.strip().isdigit() for v in line.split(","))]
    report["gpu_device_samples_util_percent_and_used_mib"]=readings
    report["benchmark_wall_s"]=time.perf_counter()-total_start
    report["benchmark_cpu_process_s"]=time.process_time()-cpu_start
    windows_counters(report)
    Path("../../results/evidence/v3-boundary/FORECAST_BENCHMARK.json").write_text(json.dumps(report,indent=2))


def run_trials(pt,p,wt,w,scaler,report):
    for n in L_VALUES:
        windows=Windows(pt,p,wt,w,np.ones(len(pt),dtype=bool),n,"synthetic")
        dataset=TrainingWindows(windows,[],0)
        trial(dataset,windows,scaler,"cuda",True)
        before,a=trial(dataset,windows,scaler,"cuda",False)
        after,b=trial(dataset,windows,scaler,"cuda",True)
        diff={}
        for key,x,y in zip(("forward","loss","gradient","updated_parameters","validation_prediction"),a,b):
            torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
            diff[key]=float((x-y).abs().max())
        report["lengths"][str(n)]=dict(baseline=before,optimized=after,max_absolute_error=diff)
        print(n,before["training_batch_wall_s"],after["training_batch_wall_s"],flush=True)


def windows_counters(report):
    import ctypes
    from ctypes import wintypes
    class Memory(ctypes.Structure):
        _fields_=[("size",wintypes.DWORD),("faults",wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in
          ("peak_ws","ws","peak_pool","pool","peak_nonpaged","nonpaged","page","peak_page")]
    info=Memory()
    info.size=ctypes.sizeof(info)
    handle=ctypes.windll.kernel32.GetCurrentProcess
    handle.restype=wintypes.HANDLE
    memory=ctypes.windll.psapi.GetProcessMemoryInfo
    memory.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
    if memory(handle(),ctypes.byref(info),info.size):
        report["peak_process_working_set_bytes"]=info.peak_ws
    counters=(ctypes.c_ulonglong*6)()
    get_io=ctypes.windll.kernel32.GetProcessIoCounters
    get_io.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_ulonglong)]
    if get_io(handle(),counters):
        report["process_io_read_bytes"]=counters[3]
        report["process_io_write_bytes"]=counters[4]


if __name__=="__main__":
    main()
