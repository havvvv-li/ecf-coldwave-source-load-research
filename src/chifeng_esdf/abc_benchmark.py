"""Bounded synthetic gradient, persistence and load measurements."""
import copy
import json
from pathlib import Path
import tempfile
import time
import torch
from classifier import Classifier
from identity import finite_gradients,save_checkpoint,load_checkpoint,write_json
from model import JointDenoiser


def clock(fn,repeats):
    torch.cuda.synchronize()
    t=time.perf_counter()
    event_a,event_b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    event_a.record()
    for _ in range(repeats):
        fn()
    event_b.record()
    torch.cuda.synchronize()
    return dict(wall_seconds=(time.perf_counter()-t)/repeats,cuda_event_seconds=event_a.elapsed_time(event_b)/1000/repeats)


if __name__=="__main__":
    import sys
    torch.manual_seed(3407)
    model=Classifier().cuda()
    x,y=torch.randn(32,48,8,device="cuda"),torch.randn(32,192,3,device="cuda")
    twin=copy.deepcopy(model)
    old=lambda net:all(p.grad.isfinite().all() for p in net.parameters())
    for net,check in ((model,old),(twin,finite_gradients)):
        optimizer=torch.optim.Adam(net.parameters(),lr=.0001)
        value=net(x,y).square().mean()
        value.backward()
        assert check(net)
        optimizer.step()
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),twin.parameters()))
    assert all(torch.equal(a.grad,b.grad) for a,b in zip(model.parameters(),twin.parameters()))
    for fn in (old,finite_gradients):
        assert fn(model)
    results={}
    for name,net in (("classifier",model),("M0",JointDenoiser("M0").cuda()),("M1",JointDenoiser("M1").cuda())):
        if name!="classifier":
            for p in net.parameters():
                p.grad=torch.ones_like(p)
        results[name]=dict(parameters_with_grad=sum(p.grad is not None for p in net.parameters()),
            previous=clock(lambda:old(net),50),reduced=clock(lambda:finite_gradients(net),50))
        p=next(net.parameters())
        old_value=p.grad.flatten()[0].clone()
        p.grad.flatten()[0]=float("nan")
        assert not old(net) and not finite_gradients(net)
        p.grad.flatten()[0]=old_value
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        path=Path(d)/"latest.pt"
        net=JointDenoiser("M0").cuda()
        opt=torch.optim.Adam(net.parameters(),lr=.0001)
        for p in net.parameters():
            p.grad=torch.ones_like(p)
        opt.step()
        state=dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=0)
        save=clock(lambda:save_checkpoint(path,state,{"fixture":True}),3)
        load=clock(lambda:load_checkpoint(path,{"fixture":True},"cuda"),3)
        log=clock(lambda:write_json(Path(d)/'epoch.json',dict(epoch=0,loss=1.,details={str(i):1. for i in range(68)})),10)
        size=path.stat().st_size
    Path(sys.argv[1]).write_text(json.dumps(dict(device=torch.cuda.get_device_name(),gradient=results,
        checkpoint_save_and_hash=save,epoch_json_write=log,checkpoint_verify_and_load=load,checkpoint_bytes=size,
        update_bitwise_equal=True,nonfinite_rejected=True),indent=2),encoding="utf-8")
