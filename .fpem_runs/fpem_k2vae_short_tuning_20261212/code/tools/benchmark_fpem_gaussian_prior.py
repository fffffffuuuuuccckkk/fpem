"""Synthetic comparison of standard-noise vs environment-Gaussian CFM.

No forecasts for real data, no quantiles or interval metrics. The old 100-draw
categorical reference only isolates the effect of changing the initial
distribution; the previous K*M all-environment generation budget is also
measured. Use a supported CUDA device to measure real peak allocated VRAM.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from models.predictive_env.environment_mixture_flow import EnvironmentMixtureResidualFlow
from models.predictive_env.environment_gaussian_prior_flow import (
    EnvironmentGaussianPriorFlow,fit_environment_gaussian_prior)


@torch.no_grad()
def old_standard_draws(model,condition,point,scale,q,m,generator,chunk,steps,all_environments=False):
    """Generation-only reference: no interval computation even for old Flow."""
    condition,point,scale,q,_=model._inputs(condition,point,scale,q)
    b,t,c=point.shape; k=model.environments
    total=m*k if all_environments else m
    r=torch.empty((b,total,c,t),device=point.device,dtype=point.dtype)
    for start in range(0,m,chunk):
        n=min(chunk,m-start)
        if all_environments:
            z=torch.randn((b,n,c,t),device=point.device,dtype=point.dtype,generator=generator)
            for e in range(k):
                idx=torch.full((b,n),e,device=point.device,dtype=torch.long)
                r[:,e*m+start:e*m+start+n]=model._integrate(condition,z,idx,steps)
        else:
            idx=torch.multinomial(q,n,replacement=True,generator=generator)
            z=torch.randn((b,n,c,t),device=point.device,dtype=point.dtype,generator=generator)
            r[:,start:start+n]=model._integrate(condition,z,idx,steps)
    return model.flow.decode_residual(r,point,scale)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--pred-len",type=int,default=24)
    p.add_argument("--channels",type=int,default=8)
    p.add_argument("--dim",type=int,default=64)
    p.add_argument("--environments",type=int,default=3)
    p.add_argument("--patch-len",type=int,default=16)
    p.add_argument("--chunk-size",type=int,default=8)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args(argv)
    if a.output.exists() or min(a.batch_size,a.pred_len,a.channels,a.dim,a.environments,
                               a.patch_len,a.chunk_size,a.steps,a.repeats,a.threads)<1:
        p.error("new output path and positive dimensions required")
    torch.set_num_threads(a.threads); torch.manual_seed(2021)
    device=torch.device(a.device)
    b,t,c,k,m=a.batch_size,a.pred_len,a.channels,a.environments,100
    rng=np.random.RandomState(2021)
    train_point=rng.randn(32,t,c).astype(np.float32)
    train_truth=train_point+rng.randn(32,t,c).astype(np.float32)*.5+.2
    train_q=rng.dirichlet(np.ones(k),32).astype(np.float32)
    stats=fit_environment_gaussian_prior(train_point,train_truth,train_q,
            source_split="train",prediction_units="dataset_standardized")
    old=EnvironmentMixtureResidualFlow(a.dim,t,c,patch_len=a.patch_len,environments=k).to(device)
    new=EnvironmentGaussianPriorFlow(a.dim,t,c,patch_len=a.patch_len,environments=k).to(device)
    new.load_state_dict(old.state_dict(),strict=False); new.set_prior(stats)
    condition=torch.randn(b,c,math.ceil(t/a.patch_len),a.dim,device=device)
    point=torch.from_numpy(train_point[:b]).to(device); truth=torch.from_numpy(train_truth[:b]).to(device)
    q=torch.from_numpy(train_q[:b]).to(device); scale=torch.ones(len(point),1,c,device=device)
    mass=torch.as_tensor(stats["mass"],device=device)

    def sync():
        if device.type=="cuda": torch.cuda.synchronize(device)

    def measure(fn):
        fn(); sync(); elapsed=[]; peaks=[]
        for _ in range(a.repeats):
            sync()
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device); baseline=torch.cuda.memory_allocated(device)
            start=time.perf_counter(); result=fn(); sync(); elapsed.append(time.perf_counter()-start)
            if device.type=="cuda": peaks.append(torch.cuda.max_memory_allocated(device)-baseline)
            del result
        return {"median_seconds":statistics.median(elapsed),"times_seconds":elapsed,
                "peak_extra_cuda_allocated_bytes":max(peaks) if peaks else None}

    def training(model):
        model.train(); model.zero_grad(set_to_none=True)
        loss,_=model.training_loss(condition,point,truth,scale,q,train_env_mass=mass,train_size=32)
        loss.backward(); model.zero_grad(set_to_none=True)
        return loss.detach()
    models={"old_standard_prior":old,"new_environment_gaussian_prior":new}
    train_results={name:{"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "persistent_buffer_bytes":sum(x.numel()*x.element_size() for x in model.buffers()),
        **measure(lambda model=model:training(model))} for name,model in models.items()}
    old.eval(); new.eval()
    sample_results={}
    for mode in ("old_standard_100_total","new_gaussian_100_total","old_standard_300_all_environments"):
        def generate():
            g=torch.Generator(device=device).manual_seed(2022)
            if mode=="new_gaussian_100_total":
                return new.sample(condition,point,scale,q,m,g,chunk_size=a.chunk_size,steps=a.steps)["y_samples"]
            return old_standard_draws(old,condition,point,scale,q,m,g,a.chunk_size,a.steps,
                       all_environments=mode.endswith("all_environments"))
        draws=m*k if mode.endswith("all_environments") else m
        sample_results[mode]={"draws_total":draws,"output_bytes":b*draws*t*c*point.element_size(),**measure(generate)}
    report={"scope":"synthetic forward/backward and sampling-only benchmark, not real experiments",
        "device":str(device),"torch_version":str(torch.__version__),
        "config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        "training_forward_backward":train_results,"sampling":sample_results,
        "notes":["No optimizer update or interval calculation.","Only an actual supported CUDA run reports peak allocated VRAM.",
                 "Old 100 uses standard Gaussian categorical initial draws; old all-environment case uses K*100 draws as in the previous iteration."]}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
