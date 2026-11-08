"""Bounded CUDA acceptance on synthetic data only."""
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from torch.nn import functional as F
from acceptance import MeasuredScore,MeasuredClassifier
from classifier import Classifier,guidance
from classifier_validation import fit_fold,internal_folds
from data import config
from identity import load_checkpoint,write_json
from model import JointDenoiser,VE,score_loss
from sampler import sample
from sde import shared_noisy_epoch
from window_builder import synthetic_windows
from augmentation_adapter import TrainingWindows,prefix

SHAPES=((48,8),(192,3))


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t,cpu=time.perf_counter(),time.process_time()
    value=fn()
    torch.cuda.synchronize()
    return value,dict(seconds=time.perf_counter()-t,cpu_seconds=time.process_time()-cpu,
                      peak_bytes=torch.cuda.max_memory_allocated())


def main(out,steps_only=False):
    torch.manual_seed(3407)
    device="cuda"
    schedule=VE().cuda()
    clean=tuple(torch.randn((32,*shape),device=device) for shape in SHAPES)
    masks=tuple(torch.ones_like(x,dtype=torch.bool) for x in clean)
    masks[0][:,:1]=False
    args=(schedule,clean,masks,torch.arange(32,device=device),3407,3)
    first=shared_noisy_epoch(*args)
    for _ in ("M0","M1","classifier"):
        replay=shared_noisy_epoch(*args)
        for a,b in zip(first,replay):
            for x,y in zip(a,b):
                assert torch.equal(x,y)
    ids,t,z,eps,mask=first
    classifier=Classifier().cuda()
    classifier.log_prior_shift.fill_(float(np.log(28)))
    grad,p=guidance(classifier,z,mask)
    assert all(a.shape==b.shape and a.isfinite().all() and (a[m]!=0).any() and (a[~m]==0).all()
               for a,b,m in zip(grad,z,mask))
    torch.testing.assert_close(p,(classifier(*z,masks=mask)-float(np.log(28))).sigmoid())
    models={name:JointDenoiser(name).cuda() for name in ("M0","M1")}
    result=dict(shape=SHAPES,device=torch.cuda.get_device_name(),steps={})
    def optimizer_step(model,name):
        opt=torch.optim.Adam(model.parameters(),lr=.0001)
        before=next(model.parameters()).detach().clone()
        loss=(F.binary_cross_entropy_with_logits(model(*z,t,mask),torch.zeros_like(t))
              if name=="classifier" else score_loss(model(*z,t,mask),eps,mask,t))
        assert loss.isfinite()
        loss.backward()
        assert all(q.grad is not None and q.grad.isfinite().all() for q in model.parameters())
        opt.step()
        assert not torch.equal(before,next(model.parameters()))
        return loss.item()
    for name,model in [*models.items(),("classifier",classifier)]:
        optimizer_step(model,name)
        val,stats=measure(lambda:optimizer_step(model,name))
        result["steps"][name]=dict(stats,loss=val)
    for name,model in models.items():
        with torch.no_grad():
            _,stats=measure(lambda:model(*z,t,mask))
        result["steps"][name]["validation_forward"]=stats
    if steps_only:
        result["fold_epoch_with_eval_and_checkpoint"]=fold_resume_check(device)
        result["resume_bitwise_equal"]=True
        write_json(out,result)
        return
    result["pc"]={}
    traces={}
    starts=[]
    c=MeasuredClassifier().cuda()
    initial=[p.detach().clone() for p in c.parameters()]
    for variant,strength in (("M0",0),("M0",5),("M0",10),("M1",5)):
        net=MeasuredScore(models[variant]).cuda()
        (state,trace),stats=measure(lambda:sample(net,c,schedule,9,3407,strength,trace=True,shapes=SHAPES,
            initial_observer=lambda z: starts.append(tuple(v.cpu().clone() for v in z))))
        assert trace.shape==(1000,18) and trace.isfinite().all()
        assert tuple(s.shape[1:] for s in state)==SHAPES
        assert torch.equal(trace[:,6:10],torch.zeros_like(trace[:,6:10])) if not strength else (trace[:,6:10]>0).any()
        assert all(torch.equal(x,y) for x,y in zip(starts[0],starts[-1]))
        traces[(variant,strength)]=trace.cpu()
        result["pc"][f"{variant}-g{strength}"]=stats
        print(variant,strength,stats,flush=True)
    assert all(torch.equal(a,b) for a,b in zip(initial,c.parameters()))
    w,p=[s[0].cpu().numpy() for s in state]
    windows=[synthetic_windows("2022-01-10",w,p,96,str(i)) for i in range(36)]
    assert all(len(v)==96 for v in windows)
    assert int(windows[0].index[0])==96
    for mult in (0,1,2,4):
        ids=prefix([str(i) for i in range(36)],mult)
        dataset=TrainingWindows(windows[0],windows[:len(ids)],0)
        assert len(dataset)==96*(1+9*mult)
    plan=json.loads(Path("DATA_MANIFEST.json").read_text())
    folds=internal_folds(plan)
    assert sorted(len(f["positive_days"]) for f in folds)==[1,1,7]
    for f in folds:
        assert all(plan[i]["analysis_split"]=="Train" for i in f["train"]+f["validation"])
    result["fold_epoch_with_eval_and_checkpoint"]=fold_resume_check(device)
    result["fold_positive_groups"]=[f["positive_days"] for f in folds]
    result["pc_fixture"]="analytic score/linear logit with actual neural operators executed at zero coefficient"
    result["trace_points"]=1000
    result["resume_bitwise_equal"]=True
    write_json(out,result)


def fold_resume_check(device="cuda"):
    rng=np.random.default_rng(3407)
    n=257
    x,y=[rng.normal(size=(n,*shape)).astype("float32") for shape in SHAPES]
    labels=np.zeros(n,dtype=int);labels[:9]=1
    arrays=(x,y,np.isfinite(x),np.isfinite(y))
    fit=np.r_[0:8,9:250];val=np.r_[8,250:257]
    cfg=dict(config(),seed=3407)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        a,b=Path(d)/"full.pt",Path(d)/"resumed.pt"
        binding={"synthetic_fold":True}
        one,stats=measure(lambda:fit_fold(arrays,labels,fit,val,cfg,[1],device,b,binding,False))
        full=fit_fold(arrays,labels,fit,val,cfg,[1,2],device,a,binding,False)
        resumed=fit_fold(arrays,labels,fit,val,cfg,[1,2],device,b,binding,True)
        assert one==full[:1] and full==resumed
        s0,s1=[load_checkpoint(p,binding,device)["model"] for p in (a,b)]
        assert all(torch.equal(s0[k],s1[k]) for k in s0)
        return dict(stats,checkpoint_bytes=a.stat().st_size)


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    main(Path(sys.argv[1]),steps_only='--steps-only' in sys.argv[2:])
