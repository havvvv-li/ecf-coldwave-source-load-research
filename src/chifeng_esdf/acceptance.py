"""Analytic checks and one paired CUDA measurement using synthetic inputs."""
import json
from pathlib import Path
import time
import unittest
import numpy as np
import torch
from torch import nn
from model import VE, JointDenoiser, Classifier, guidance, frozen, sample, sigma, score_loss

OUT = Path(__file__).parent/"evidence"


class OracleScore(nn.Module):
    def forward(self,x,y,t):
        var = 1+sigma(t)[:,None,None].square()
        return -x/var,-y/var


class OracleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.08))
        self.register_buffer("log_prior_shift",torch.tensor(0.))

    def forward(self,x,y):
        return self.weight*(x.sum((1,2))+y.sum((1,2)))/480**.5


class MeasuredScore(OracleScore):
    def __init__(self,network):
        super().__init__()
        self.network = network

    def forward(self,x,y,t):
        return tuple(a+0*b for a,b in zip(super().forward(x,y,t),self.network(x,y,t)))


class MeasuredClassifier(OracleClassifier):
    def __init__(self):
        super().__init__()
        self.network = Classifier()

    def forward(self,x,y):
        return super().forward(x,y)+0*self.network(x,y)


class Tests(unittest.TestCase):
    def test_analytic_gradient(self):
        c = OracleClassifier()
        z = torch.zeros(2,24,8),torch.zeros(2,96,3)
        with frozen(c):
            grad,p = guidance(c,z)
            for value in grad:
                self.assertTrue(torch.allclose(value,torch.full_like(value,.5*.08/480**.5)))
            self.assertTrue((c(*(a+b for a,b in zip(z,grad))).sigmoid()>p).all())
        self.assertIsNone(c.weight.grad)

    def test_ve_loss_and_unet(self):
        schedule = VE()
        x,y = torch.randn(2,24,8),torch.randn(2,96,3)
        masks = x.isfinite(),y.isfinite()
        idx = torch.tensor([0,999])
        t = schedule.time(idx)
        z,eps = schedule.noise((x,y),idx,torch.Generator().manual_seed(2),masks)
        self.assertTrue(torch.allclose(z[0],x+sigma(t)[:,None,None]*eps[0]))
        self.assertLess(score_loss(tuple(-e/sigma(t)[:,None,None] for e in eps),eps,masks,t).item(),1e-12)
        for variant in ("M0","M1"):
            net = JointDenoiser(variant)
            y0 = z[1].detach().requires_grad_()
            out = net(z[0],y0,t)
            self.assertEqual(tuple(out[0].shape),(2,24,8))
            grad = torch.autograd.grad(out[0].sum(),y0,retain_graph=True)[0]
            self.assertTrue((grad.abs().sum((0,1))>0).all())
            score_loss(out,eps,masks,t).backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))
            if variant=="M1":
                self.assertGreater(net.variables.attention.in_proj_weight.grad.norm().item(),0)

    def test_oracle_1000_reproducibility(self):
        schedule = VE()
        net, c = OracleScore(),OracleClassifier()
        a,_ = sample(net,c,schedule,1,2,5)
        b,_ = sample(net,c,schedule,1,2,5)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))


def benchmark():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = "cuda"
    torch.manual_seed(2)
    schedule = VE().to(device)
    x,y = torch.zeros(32,24,8,device=device),torch.zeros(32,96,3,device=device)
    t = torch.full((32,),.5,device=device)
    networks = {"M0":JointDenoiser(),"M1":JointDenoiser("M1"),"classifier":Classifier()}
    bench = {}
    for name,net in networks.items():
        net.to(device)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        out = net(x,y,t)
        loss = sum(v.square().mean() for v in out) if isinstance(out,tuple) else out.square().mean()
        torch.cuda.synchronize()
        mid = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        bench[name] = dict(parameters=sum(p.numel() for p in net.parameters()),
                           forward_seconds=mid-begin,backward_seconds=time.perf_counter()-mid,
                           peak_bytes=torch.cuda.max_memory_allocated())
        net.cpu()
    (OUT/"TRAIN_RESOURCE.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),
        vram_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,batch=32,
        components=bench),indent=2))
    net = MeasuredScore(networks["M0"]).cuda()
    classifier = MeasuredClassifier().cuda()
    before = {k:v.clone() for k,v in classifier.state_dict().items()}
    result, arrays = {}, {}
    for strength in (0,5,10):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        state,trace = sample(net,classifier,schedule,9,2,strength,trace=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        assert len(trace)==1000
        result[strength] = dict(seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
            probability=classifier(*state).sigmoid().mean().item(),
            minima=[z.min().item() for z in state],maxima=[z.max().item() for z in state],
            seconds_9_18_36=[elapsed*k for k in (1,2,4)])
        arrays[f"trace_{strength}"] = trace.cpu().numpy()
        arrays[f"x_{strength}"],arrays[f"y_{strength}"] = [v.cpu().numpy() for v in state]
        print(strength,result[strength],flush=True)
    assert all(torch.equal(before[k],v) for k,v in classifier.state_dict().items())
    assert all(p.grad is None for p in classifier.parameters())
    assert result[0]["probability"] < result[5]["probability"] < result[10]["probability"]
    np.savez_compressed(OUT/"VE_PC_SYNTHETIC.npz",**arrays)
    (OUT/"PC_RESOURCE_AND_DIAGNOSTICS.json").write_text(json.dumps(dict(
        fixture="analytic score and linear logit, with zero-weight U-Net/CNN execution for timing",
        batch=9,steps=1000,seed=2,classifier_unchanged=True,runs=result,
        trace_columns=["t","probability"]+[f"{kind}_{v}" for kind in ("score","grad","ratio")
        for v in ("weather","wind","pv","load")]+["x_min","y_min","x_max","y_max"]),indent=2))


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    if sys.argv[1:]==["--benchmark"]:
        benchmark()
    else:
        unittest.main(verbosity=2)
