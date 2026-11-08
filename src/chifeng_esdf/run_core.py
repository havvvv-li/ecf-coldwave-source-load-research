"""Run the six L=96 core fits only after both explicit approvals."""
import argparse
from pathlib import Path
import subprocess
import sys
from data import HERE,config,digest
from identity import authorize,freeze_setup

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("freeze","approval","root"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    length=freeze_setup(a.freeze)
    seeds=config()["seeds"]
    authorize(a.approval,"DIFFUSION_TRAINING",length=length,freeze_sha256=digest(a.freeze),
              seeds=seeds,components=["M0","M1","classifier"])
    for seed in seeds:
        for name in ("M0","M1","classifier"):
            command=[sys.executable,"-B",str(HERE/"train.py"),"--freeze",str(a.freeze),
                     "--approval",str(a.approval),"--run",str(a.root/f"seed{seed}"),"--seed",str(seed),
                     "--component","classifier" if name=="classifier" else "denoiser"]
            if name!="classifier":
                command+=["--variant",name]
            if a.resume:
                command+=["--resume"]
            subprocess.run(command,check=True)
