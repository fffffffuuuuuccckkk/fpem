"""Compare old categorical and new all-environment weighted sampling costs.

Legacy categorical sampling is retained *only* as a benchmark reference;
no production prediction or selection path uses it. Both use identical
shared network parameters, integrator, condition and ODE step count.
Run on CUDA to measure synchronized latency and peak allocated GPU bytes.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from models.predictive_env.environment_mixture_flow import EnvironmentMixtureResidualFlow
from models.predictive_env.probability_heads import FlowResidualHead


@torch.no_grad()
def previous_categorical_reference(model, condition, point, scale, q, draws, generator, chunk, steps):
    """Benchmark-only reproduction of the historical Monte Carlo mixture."""
    condition, point, scale, q, _ = model._inputs(condition,point,scale,q)
    parts=[]
    for start in range(0,draws,chunk):
        n=min(chunk,draws-start)
        e=torch.multinomial(q,n,replacement=True,generator=generator)
        z=torch.randn((len(point),n,model.channels,model.pred_len),device=point.device,
                      dtype=point.dtype,generator=generator)
        parts.append(model._integrate(condition,z,e,steps))
    r=torch.cat(parts,1)
    y=model.flow.decode_residual(r,point,scale)
    return {"y_samples":y,"y_mean":y.mean(1),"y_median":y.median(1).values,
            "lower_95":torch.quantile(y,.025,dim=1),"upper_95":torch.quantile(y,.975,dim=1)}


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
    p.add_argument("--samples",type=int,default=100,help="M per environment (old reference uses M total)")
    p.add_argument("--chunk-size",type=int,default=8)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args(argv)
    if min(args.batch_size,args.pred_len,args.channels,args.dim,args.environments,args.patch_len,
           args.samples,args.chunk_size,args.steps,args.repeats,args.threads)<1:
        p.error("all dimensions/counts must be positive")
    if args.output.exists():
        p.error("choose a new output file")
    torch.set_num_threads(args.threads)
    torch.manual_seed(2021)
    device=torch.device(args.device)
    model=EnvironmentMixtureResidualFlow(args.dim,args.pred_len,args.channels,
        patch_len=args.patch_len,environments=args.environments).to(device).eval()
    b,t,c,k,m=args.batch_size,args.pred_len,args.channels,args.environments,args.samples
    x=torch.randn(b,c,math.ceil(t/args.patch_len),args.dim,device=device)
    point=torch.randn(b,t,c,device=device); scale=torch.ones(b,1,c,device=device)
    q=torch.softmax(torch.randn(b,k,device=device),-1)
    nparams=sum(p.numel() for p in model.parameters())
    unconditioned_params=sum(p.numel() for p in FlowResidualHead(args.dim,t,args.patch_len).parameters())

    def sample(mode,seed):
        generator=torch.Generator(device=device).manual_seed(seed)
        if mode=="new_weighted_M_per_environment":
            return model.sample(x,point,scale,q,m,generator,chunk_size=args.chunk_size,steps=args.steps)
        draws=m if mode=="old_categorical_M_total" else k*m
        return previous_categorical_reference(model,x,point,scale,q,draws,generator,args.chunk_size,args.steps)

    def sync():
        if device.type=="cuda": torch.cuda.synchronize(device)

    reports={}
    for mode in ("old_categorical_M_total","new_weighted_M_per_environment","old_categorical_KM_total"):
        sample(mode,100); sync()  # warmup, not timed
        timings=[]; peak=[]; total=0
        for i in range(args.repeats):
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device)
                baseline=torch.cuda.memory_allocated(device)
            sync(); started=time.perf_counter()
            result=sample(mode,200+i); sync()
            timings.append(time.perf_counter()-started)
            if device.type=="cuda": peak.append(torch.cuda.max_memory_allocated(device)-baseline)
            total=int(result["y_samples"].shape[1]); del result
        reports[mode]={"parameters":nparams,"draws_total":total,
            "median_sampling_and_interval_seconds":statistics.median(timings),
            "timings_seconds":timings,"peak_extra_cuda_allocated_bytes":max(peak) if peak else None,
            "output_y_samples_bytes":b*total*t*c*point.element_size(),
            "max_integrator_chunk_trajectories":min(args.chunk_size,m if mode!="old_categorical_KM_total" else k*m)}
    payload={"scope":"synthetic inference benchmark; not forecasting accuracy or full training",
        "config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "torch_version":str(torch.__version__),"device":str(device),
        "unconditioned_base_flow_parameters":unconditioned_params,"shared_environment_flow_parameters":nparams,
        "parameter_change_vs_previous_environment_flow":0,"results":reports,
        "notes":["Same model weights for all three modes; includes interval computation, excludes external metrics and data loading.",
                  "New sampling integrates K*M trajectories instead of M; ODE work scales by K at fixed M.",
                  "Chunking limits simultaneous ODE paths; retained complete trajectories and weighted quantile workspaces grow with total draws.",
                  "CUDA peak is measured only when a supported CUDA device is selected; CPU output bytes are not peak memory."]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(payload,indent=2))


if __name__=="__main__": main()
