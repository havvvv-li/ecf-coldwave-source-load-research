import torch
from torch import nn
from popt_models import build_model

ARMS=('H1','H2','H3-Static','H3-Dynamic','H4')
SEEDS=(42,3407)

def adapter(width):
    layers=nn.Sequential(nn.Linear(24,width),nn.ReLU(),nn.Linear(width,16))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers

class DualPath(nn.Module):
    def __init__(self,arm,anchor,seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.o4=build_model('O4')
            self.o4.load_state_dict(anchor,strict=True)
            self.o4.requires_grad_(False).eval()
            self.shared=adapter(36)
            self.private=nn.ModuleList(adapter(4) for _ in range(3))
            self.routers=nn.ModuleList()
            if arm.startswith('H3'):
                self.context=nn.Parameter(torch.zeros(6,8))
                for _ in range(6):
                    net=nn.Sequential(nn.Linear(8,8),nn.ReLU(),nn.Linear(8,1))
                    nn.init.zeros_(net[-1].weight)
                    nn.init.zeros_(net[-1].bias)
                    self.routers.append(net)
    def train(self,mode=True):
        super().train(mode)
        self.o4.eval()
        return self
    def gate_logits(self,z):
        if not len(self.routers):
            return z.new_zeros((*z.shape[:2],6))
        u=z*(1. if self.arm=='H3-Dynamic' else 0.)
        return torch.cat([net(u+self.context[k]) for k,net in enumerate(self.routers)],-1)

    def gates(self,z):
        return 1+.5*torch.tanh(self.gate_logits(z))

    def extract(self,x,history,process):
        with torch.no_grad():
            h=self.o4.encode_base(x,history)
            z=self.o4.encode_process(process)
            features=torch.cat((h,z.repeat_interleave(4,dim=1)),-1)
            hidden=h+self.o4.adapter(features)
        return hidden,z,features
    def render(self,hidden,s,p,g,shared=True,private=True):
        if not shared and not private:
            return self.o4.predict_heads(hidden)
        gates=g.repeat_interleave(4,dim=1)
        values=[]
        for k,head in enumerate(self.o4.base.heads):
            value=hidden
            if shared:
                value=value+s*gates[...,k:k+1]
            if private:
                value=value+p[k]*gates[...,k+3:k+4]
            values.append(head(value.transpose(1,2)))
        return torch.cat(values,dim=1).transpose(1,2)
    def forward(self,x,history,process,off=False,diagnostic=False,latents=False,baseline=False):
        hidden,z,features=self.extract(x,history,process)
        if off:
            return self.o4.predict_heads(hidden)
        hs=self.shared[1](self.shared[0](features))
        hp=[net[1](net[0](features)) for net in self.private]
        s=self.shared[2](hs)
        p=[net[2](h) for net,h in zip(self.private,hp)]
        logits=self.gate_logits(z)
        g=1+.5*torch.tanh(logits)
        result=self.render(hidden,s,p,g)
        if latents:
            return result,(hs,*hp)
        if baseline:
            return result,self.o4.predict_heads(hidden)
        if not diagnostic:
            return result
        return result,dict(baseline=self.render(hidden,s,p,g,False,False),
            shared_only=self.render(hidden,s,p,g,True,False),
            private_only=self.render(hidden,s,p,g,False,True),
            ungated=self.render(hidden,s,p,torch.ones_like(g)),
            mean_state=self.render(hidden,s,p,self.gates(z.mean(1,keepdim=True).expand_as(z))),
            shared_residual=s.abs().mean(-1),private_residual=torch.stack([v.abs().mean(-1) for v in p],-1),
            gates=g,gate_logits=logits)

def fairness():
    return [dict(arm=a,added_parameters=2566 if a.startswith('H3') else 2032,
                 frozen_parameters=6427,added_linear_MAC_per_day=194688 if a.startswith('H3') else 184320)
            for a in ARMS]

