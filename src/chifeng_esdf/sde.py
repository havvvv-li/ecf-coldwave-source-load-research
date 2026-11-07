"""VE schedule and denoising score matching."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def sigma(t):
    return .01*torch.exp(math.log(5000)*t)


def normal(z,generator):
    return torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=generator)


class VE(nn.Module):
    steps = 1000

    def __init__(self):
        super().__init__()
        grid = torch.linspace(0,1,self.steps)
        scales = sigma(grid)
        self.register_buffer("grid",grid)
        self.register_buffer("variance_delta",scales.square()-F.pad(scales[:-1].square(),(1,0)))

    def time(self,index):
        return self.grid[index]

    def noise(self,clean,index,generator,masks):
        scale = sigma(self.time(index))[:,None,None]
        eps = tuple(normal(z,generator) for z in clean)
        return tuple(torch.where(m,z+scale*e,0.) for z,e,m in zip(clean,eps,masks)),eps


def score_loss(pred,eps,masks,t,per_day=False):
    terms = []
    for s,e,m in zip(pred,eps,masks):
        error = (sigma(t)[:,None,None]*s+e).square()
        if per_day:
            terms.append(torch.where(m,error,0.).sum((1,2))/m.sum((1,2)))
        else:
            terms.append(error[m].mean())
    return (terms[0]+terms[1])*.5




def shared_noisy_epoch(schedule, clean, masks, ids, seed, epoch):
    """One canonical Train ordering shared across both denoisers and classifier."""
    device = ids.device
    rng = torch.Generator(device=device).manual_seed(seed+epoch)
    order = ids[torch.randperm(len(ids),device=device,generator=rng)]
    index = torch.randint(schedule.steps,(len(order),),device=device,generator=rng)
    mask = tuple(m[order] for m in masks)
    state, eps = schedule.noise(tuple(z[order] for z in clean),index,rng,mask)
    return order, schedule.time(index), state, eps, mask
