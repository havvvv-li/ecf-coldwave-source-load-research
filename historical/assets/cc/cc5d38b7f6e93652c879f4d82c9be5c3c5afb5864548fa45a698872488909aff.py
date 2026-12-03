import json
import time
import torch
from wcsl import M0, dsm, normal, rng

torch.backends.cudnn.deterministic = True
g = rng("cuda",42)
x = torch.rand((331,24,8),device="cuda",generator=g)
y = torch.rand((331,96,3),device="cuda",generator=g)
eps = normal(y,g)
t = torch.randint(1000,(len(y),),device="cuda",generator=g)
metrics = {}
for arm in ("T1","W8"):
    torch.manual_seed(3407)
    model = M0().cuda()
    opt = torch.optim.Adam(model.parameters(),lr=1e-4)
    def epoch():
        for i in range(0,263,32):
            sl = slice(i,min(i+32,263))
            opt.zero_grad(set_to_none=True)
            loss = dsm(model,x[sl],y[sl],arm,t[sl],eps[sl])
            assert loss.isfinite()
            loss.backward()
            opt.step()
        with torch.no_grad():
            for i in range(263,331,32):
                sl = slice(i,i+32)
                assert dsm(model,x[sl],y[sl],arm,t[sl],eps[sl]).isfinite()
    epoch()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    begin.record()
    for _ in range(5):
        epoch()
    end.record()
    end.synchronize()
    metrics[arm] = {"wall_s_per_epoch":(time.perf_counter()-start)/5,"cuda_elapsed_s_per_epoch":begin.elapsed_time(end)/5000,
                    "allocated_peak_bytes":torch.cuda.max_memory_allocated(),"reserved_peak_bytes":torch.cuda.max_memory_reserved()}
free,total = torch.cuda.mem_get_info()
print(json.dumps({"epochs_each":5,"batch":32,"train":263,"val":68,"gpu_free":free,"gpu_total":total,"arms":metrics},indent=2))
