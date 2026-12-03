"""Targeted tests and budget with synthetic data only."""
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
import run
from wcsl import dsm, M0, rng

def test_output_guard(root):
    prior=run.OUTPUT
    try:
        run.OUTPUT=root/"output"
        run.OUTPUT.mkdir()
        run.write(run.OUTPUT/"RUN_IDENTITY.json",{"synthetic":True})
        (run.OUTPUT/"COMPLETE.tmp").write_text("interrupted receipt")
        names=run.result_files()
        assert set(names)=={"RUN_IDENTITY.json"}
        run.write(run.OUTPUT/"COMPLETE.json",{n:run.digest(p) for n,p in names.items()})
        inputs=(None,)*11
        run.execute({"synthetic":True},*inputs)
        try:
            run.execute({"synthetic":False},*inputs)
        except ValueError:
            pass
        else:
            raise AssertionError("Unrecognized output root accepted")
    finally:
        run.OUTPUT=prior

def test(root, x, y):
    test_output_guard(root)
    tr = torch.arange(35,device=x.device)
    va = torch.arange(35,40,device=x.device)
    a,b = root/"continuous",root/"resume"
    a.mkdir()
    b.mkdir()
    binding = {"synthetic":True}
    args = ("T1",3407,x,y,tr,va,binding)
    bank = run.validation_bank(y,va,3407)
    assert torch.equal(bank,run.validation_bank(y,va,3407))
    assert not torch.equal(bank[0],bank[1])
    m = M0().to(x.device).eval()
    metric,grid = run.validate(m,x,y,"T1",va,bank)
    for i,node in enumerate(run.VAL_NODES):
        k = torch.full((len(va),),node,device=x.device,dtype=torch.long)
        with torch.no_grad():
            s,n = dsm(m,x[va],y[va],"T1",k,bank[i],channel_stats=True)
        np.testing.assert_allclose(grid[i],(s/n).cpu().numpy(),rtol=1e-6)
    assert metric == np.mean(grid)
    run.fit(a,*args,epochs=3)
    assert run.fit(b,*args,epochs=3,stop_after=1) is None
    run.fit(b,*args,epochs=3)
    assert run.read(a/"history.json")==run.read(b/"history.json")
    for name, v in torch.load(a/"best.pt",weights_only=True).items():
        assert torch.equal(v,torch.load(b/"best.pt",weights_only=True)[name])
    saved = (b/"train_state.pt").stat().st_mtime_ns
    run.fit(b,*args,epochs=3)
    assert saved==(b/"train_state.pt").stat().st_mtime_ns
    def forbidden():
        raise AssertionError("Committed batch was regenerated")
    for batch,dates in enumerate([["day1","day2"],["day3"]]):
        path=root/f"batch{batch}"
        expected=np.zeros((len(dates),4,96,3),np.float32)
        out,receipt=run.generate_batch(path,binding,dates,batch,lambda:(expected,"01"*32))
        np.testing.assert_array_equal(out,expected)
        np.testing.assert_array_equal(run.generate_batch(path,binding,dates,batch,forbidden)[0],expected)
        try:
            run.generate_batch(path,binding,dates,batch+1,forbidden)
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong seed accepted")
        with (path/"normalized.npy").open("ab") as file:
            file.write(b"corruption")
        try:
            run.generate_batch(path,binding,dates,batch,forbidden)
        except ValueError:
            pass
        else:
            raise AssertionError("Corrupt batch accepted")

def main():
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device = torch.device("cuda")
    g=rng(device,42)
    x=torch.rand((331,24,8),device=device,generator=g)
    y=torch.rand((331,96,3),device=device,generator=g)
    with tempfile.TemporaryDirectory(dir=run.HERE) as temp:
        root=Path(temp)
        test(root,x,y)
        tr=torch.arange(263,device=device)
        va=torch.arange(263,331,device=device)
        result={}
        for arm in ("T1","W8"):
            folder=root/arm
            folder.mkdir()
            args=(folder,arm,42,x,y,tr,va,{"synthetic":True})
            run.fit(*args,epochs=6,stop_after=1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            run.fit(*args,epochs=6,stop_after=6)
            torch.cuda.synchronize()
            result[arm]={"wall_s_per_epoch":(time.perf_counter()-start)/5,
                         "peak_cuda_bytes":torch.cuda.max_memory_allocated(),
                         "checkpoint_bytes":(folder/"train_state.pt").stat().st_size}
    print(json.dumps({"pass":True,"gpu":torch.cuda.get_device_name(),"synthetic_train_days":263,"synthetic_val_days":68,
                      "timed_epochs_per_arm":5,"arms":result,
                      "tests":["8x3 DSM","fixed validation noise","interruption equivalence","training reuse",
                               "batch reuse","batch wrong seed rejected","batch corruption rejected","final receipt and output identity guard"]},indent=2))
if __name__=="__main__":
    main()

