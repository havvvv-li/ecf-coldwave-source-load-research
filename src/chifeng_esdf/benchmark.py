"""Bounded synthetic benchmark at maximum v3 shapes."""
import io
import json
import shutil
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from acceptance import MeasuredScore, MeasuredClassifier
from data import config, fit_scaler
from model import JointDenoiser, Classifier, VE, sample, score_loss
from forecast_model import ForecastTCN
from forecast_scaler import ForecastScaler
from augmentation_adapter import TrainingWindows
from window_builder import synthetic_windows


def gpu_measure(function):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, stop = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin,cpu = time.perf_counter(),time.process_time()
    start.record()
    result = function()
    stop.record()
    torch.cuda.synchronize()
    return result,dict(wall_seconds=time.perf_counter()-begin,cpu_seconds=time.process_time()-cpu,
        cuda_event_seconds=start.elapsed_time(stop)/1000,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved())


def main():
    torch.manual_seed(3407)
    rng = np.random.default_rng(3407)
    cfg = config()
    schedule = VE().cuda()
    x,y = torch.rand(32,96,8,device="cuda"),torch.rand(32,384,3,device="cuda")
    index = torch.full((32,),550,device="cuda")
    t = schedule.time(index)
    masks = x.isfinite(),y.isfinite()
    state, eps = schedule.noise((x,y),index,torch.Generator(device="cuda").manual_seed(3407),masks)
    xraw,yraw = rng.normal(size=(36,96,8)),rng.normal(size=(36,384,3))
    splits = ["Train"]*36
    packed = io.BytesIO()
    np.savez_compressed(packed,x=xraw,y=yraw)
    began,cpu = time.perf_counter(),time.process_time()
    packed.seek(0)
    with np.load(packed,allow_pickle=False) as contents:
        xraw,yraw = contents["x"],contents["y"]
    synthetic_load = dict(wall_seconds=time.perf_counter()-began,cpu_seconds=time.process_time()-cpu,
                          bytes=len(packed.getbuffer()))
    began,cpu = time.perf_counter(),time.process_time()
    fit_scaler(xraw,splits,weather=True)
    scaler = ForecastScaler.fit(xraw,yraw,splits,"synthetic")
    scaling = dict(wall_seconds=time.perf_counter()-began,cpu_seconds=time.process_time()-cpu)
    began,cpu = time.perf_counter(),time.process_time()
    days = [synthetic_windows("2022-01-10",w,p,288,f"fixture-{i}") for i,(w,p) in enumerate(zip(xraw,yraw))]
    ds = TrainingWindows(days[0],days[1:],0)
    def batch():
        return [torch.from_numpy(v).cuda() for v in ds.batch(np.arange(32),scaler)[:2]]
    cpu_build = dict(wall_seconds=time.perf_counter()-began,cpu_seconds=time.process_time()-cpu,windows=len(ds))
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        disk_free_bytes=shutil.disk_usage(Path.cwd()).free,components={},cpu_build=cpu_build,
        scaling=scaling,synthetic_load=synthetic_load,vram_bytes=torch.cuda.get_device_properties(0).total_memory)
    for name, net in (("M0",JointDenoiser()),("classifier",Classifier()),("M1",JointDenoiser("M1")),("TCN",ForecastTCN())):
        net.cuda()
        opt = (torch.optim.AdamW(net.parameters(),lr=.001) if name=="TCN" else
               torch.optim.Adam(net.parameters(),lr=.0001))
        def step():
            opt.zero_grad(set_to_none=True)
            for _ in range(4 if name=="TCN" else 1):
                if name=="TCN":
                    inputs,targets = batch()
                    loss = F.mse_loss(net(inputs),targets)/4
                elif name=="classifier":
                    loss = F.binary_cross_entropy_with_logits(net(*state,t,masks),torch.zeros_like(t))
                else:
                    loss = score_loss(net(*state,t,masks),eps,masks,t)
                loss.backward()
            opt.step()
            return float(loss.detach())
        step()
        loss,stats = gpu_measure(step)
        assert np.isfinite(loss) and all(p.grad.isfinite().all() for p in net.parameters())
        storage = io.BytesIO()
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict()),storage)
        stats.update(parameters=sum(p.numel() for p in net.parameters()),checkpoint_bytes=storage.tell())
        result["components"][name] = stats
        net.cpu()
        del opt
        torch.cuda.empty_cache()
    net = MeasuredScore(JointDenoiser().cuda()).cuda()
    classifier = MeasuredClassifier().cuda()
    saved = {k:v.clone() for k,v in classifier.state_dict().items()}
    result["pc"] = {}
    traces = {}
    for strength in cfg["guidance"]:
        (out,trace),stats = gpu_measure(lambda:sample(net,classifier,schedule,9,3407,strength,True,
                                                     shapes=((96,8),(384,3))))
        assert trace.shape==(1000,18) and all(o.isfinite().all() for o in out)
        assert all(torch.equal(saved[k],v) for k,v in classifier.state_dict().items())
        stats["final_probability"] = classifier(*out).sigmoid().mean().item()
        result["pc"][str(strength)] = stats
        traces[str(strength)] = trace.cpu().numpy()
        print(strength, stats,flush=True)
    np.savez_compressed("evidence/GPU_PC_TRACE.npz",**traces)
    Path("evidence/GPU_RESOURCE.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

