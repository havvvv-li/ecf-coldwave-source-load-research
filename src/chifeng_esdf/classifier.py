"""Shared binary noisy-input classifier and input-gradient guidance."""
import torch
from torch import nn
from torch.nn import functional as F

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("log_prior_shift",torch.tensor(0.))
        self.branches = nn.ModuleList(nn.Sequential(
            nn.Conv1d(n,32,3,padding=1),nn.Sigmoid(),nn.Conv1d(32,64,3,padding=1),
            nn.Sigmoid(),nn.AdaptiveMaxPool1d(1)) for n in (16,6))
        self.head = nn.Linear(128,1)

    def forward(self,x,y,t=None,masks=None):
        masks = masks if masks is not None else (torch.ones_like(x),torch.ones_like(y))
        features = [branch(torch.cat((z,m.to(z)),-1).transpose(1,2)).squeeze(-1)
                    for branch,z,m in zip(self.branches,(x,y),masks)]
        return self.head(torch.cat(features,-1)).squeeze(-1)


def cold_logit(classifier,state):
    return classifier(*state)-classifier.log_prior_shift


def guidance(classifier,state):
    with torch.enable_grad():
        values = tuple(z.detach().requires_grad_() for z in state)
        logits = cold_logit(classifier,values)
        grad = torch.autograd.grad(F.logsigmoid(logits).sum(),values)
    return grad,logits.detach().sigmoid()


