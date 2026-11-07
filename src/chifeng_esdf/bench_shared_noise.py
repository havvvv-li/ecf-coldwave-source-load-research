"""Bounded synthetic measurement of the changed training perturbation path."""
import json
import torch
from benchmark import gpu_measure
from sde import VE, shared_noisy_epoch


if __name__=="__main__":
    x = torch.zeros(263,96,8,device="cuda")
    y = torch.zeros(263,384,3,device="cuda")
    masks = x.isfinite(),y.isfinite()
    ids = torch.arange(len(x),device="cuda")
    schedule = VE().cuda()
    def perturb():
        return shared_noisy_epoch(schedule,(x,y),masks,ids,3407,0)
    perturb()
    outputs,stats = gpu_measure(perturb)
    assert outputs[2][0].shape==x.shape and outputs[2][1].shape==y.shape
    assert all(a.isfinite().all() for a in outputs[2])
    print(json.dumps(dict(device=torch.cuda.get_device_name(),days=len(ids),shapes=[list(x.shape),list(y.shape)],
                          **stats),indent=2))

