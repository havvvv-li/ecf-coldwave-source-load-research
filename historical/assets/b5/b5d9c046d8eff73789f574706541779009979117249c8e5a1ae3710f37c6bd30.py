import torch

LAMBDA_SEP=.01
LAMBDA_ANCHOR=.10

def separation(latents):
    centered=[]
    deviations=[]
    for tensor in latents:
        flat=tensor.reshape(-1,tensor.shape[-1])
        centered.append(flat-flat.mean(0))
        deviations.append((centered[-1].square().mean(0)+1e-12).sqrt())
    units=[v/d.clamp_min(.001) for v,d in zip(centered,deviations)]
    group_corr=torch.stack([((units[0].T@p)/len(p)).square().mean() for p in units[1:]])
    guard=torch.stack([((.05-d).clamp_min(0)/.05).square().mean() for d in deviations]).mean()
    low=torch.stack([(d<.001).float().mean() for d in deviations])
    return group_corr.mean()+.1*guard,group_corr,guard,low

