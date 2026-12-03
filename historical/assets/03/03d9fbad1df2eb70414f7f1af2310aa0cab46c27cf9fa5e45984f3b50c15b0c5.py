import json
import time
import torch
import numpy as np
from quality import evaluate
from wcsl import M0, sample, condition, dsm, rng, normal

device = torch.device("cuda")
torch.backends.cudnn.deterministic = True
torch.manual_seed(3407)
model = M0().to(device)
g = rng(device,42)
x = torch.rand((263,24,8),device=device,generator=g)
y = torch.rand((263,96,3),device=device,generator=g)
t = torch.randint(1000,(32,),device=device,generator=g)
eps = normal(y[:32],g)
xm = x.clone()
xm[...,1:] += 90
m = y[:32].isfinite()
w,wm = condition(x[:32],"T1")
v,vm = condition(xm[:32],"T1")
assert not wm[...,1:].any() and not w[...,1:].any()
assert torch.equal(w,v) and torch.equal(wm,vm)
with torch.no_grad():
    assert torch.equal(model(w,y[:32],t/999,wm,m),model(v,y[:32],t/999,vm,m))
    a,am = condition(x[:32],"W8")
    b,bm = condition(xm[:32],"W8")
    assert not torch.allclose(model(a,y[:32],t/999,am,m),model(b,y[:32],t/999,bm,m))
power = y[:32].clone()
power[0,0,0] = float("nan")
assert torch.isfinite(dsm(model,x[:32],power,"W8",t,eps))
before = x.clone()
optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
start = time.perf_counter()
for arm in ("T1","W8"):
    for i in range(10):
        optimizer.zero_grad(set_to_none=True)
        loss = dsm(model,x[:32],y[:32],arm,t,eps)
        loss.backward()
        assert torch.isfinite(loss)
        assert model.enc[0][0].conv.weight.grad.abs().sum() > 0
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        optimizer.step()
torch.cuda.synchronize()
train = time.perf_counter()-start
stats = {}
for arm in ("T1","W8"):
    visited = []
    inputs = condition(x[:16],arm)
    def observe(i,stage,values,mask):
        visited.append((i,stage))
        assert values is inputs_cache[0][0] and mask is inputs_cache[0][1] if inputs_cache else True
        if not inputs_cache:
            assert torch.equal(values,inputs[0]) and torch.equal(mask,inputs[1])
            inputs_cache.append((values,mask))
    inputs_cache = []
    start = time.perf_counter()
    result,initial = sample(model.eval(),x[:16],arm,42,observe)
    assert result.shape == (16,96,3) and result.isfinite().all()
    assert visited == [(i,p) for i in reversed(range(1000)) for p in ("C","P")]
    stats[arm] = {"wall_seconds":time.perf_counter()-start,"initial_sha256":initial,"updates":len(visited)}
again,again_sha = sample(model,x[:16],"W8",42)
assert again_sha == initial
torch.testing.assert_close(again,result,rtol=0,atol=0)
assert torch.equal(x,before)
zn = result.cpu().numpy().reshape(4,4,96,3)
lo,span = np.array([1.,2.,3.]),np.array([4.,5.,6.])
raw = zn*span+lo
np.testing.assert_allclose((raw-lo)/span,zn,atol=1e-10)
out = evaluate(raw,np.clip(zn,0,1)*span+lo,y[:4].cpu().numpy(),x[:4].cpu().numpy(),y.cpu().numpy(),lo,span)
assert len(out["raw"]["within_day_w1"])==4 and out["raw"]["nonfinite"]==0
assert out["reference"]["pooled_w1"] == [0,0,0]
assert stats["T1"]["initial_sha256"] == stats["W8"]["initial_sha256"]
print(json.dumps({"pass":True,"gpu":torch.cuda.get_device_name(),"peak_cuda_bytes":torch.cuda.max_memory_allocated(),
                  "parameters":sum(p.numel() for p in model.parameters()),"20_train_batches_s":train,"pc_batch16":stats},indent=2))
