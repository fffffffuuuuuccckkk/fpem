"""CMNIST EIIL environment inference, adapted to time-series forecast MSE.

Reference: ecreager/eiil, commit 0e9daed7198ea7206b9cd673982b6f2823f28a2f,
opt_env/utils/opt_utils.py, split_data_opt. There is one standard-normal
logit per TRAIN window, two complementary sigmoid assignments and a fixed
scalar probe equal to one. Each weighted loss is averaged over *all* TRAIN
windows, then the mean of the two squared probe gradients is maximized.

The forecasting loss is quadratic in the scalar probe. Compute its three
per-window sufficient statistics in bounded chunks, then use actual
PyTorch autograd for both the probe gradients and logit optimization. This
is the same loss/gradient as directly scaling every forecast coordinate;
no analytic substitute for the environment-logit gradient is used.
"""
from __future__ import annotations

import math

import numpy as np
import torch


ORIGINAL_EIIL_PROTOCOL = "original_eiil_scalar_mse_sample_level_v1"
ORIGINAL_EIIL_GRADIENT_TYPE = "scalar_multiplicative_mse_autograd"
ORIGINAL_EIIL_ENV_NUM = 2
ORIGINAL_EIIL_STEPS = 10_000
ORIGINAL_EIIL_LR = 0.001
ORIGINAL_EIIL_SOURCE = (
    "https://github.com/ecreager/eiil/blob/0e9daed7198ea7206b9cd673982b6f2823f28a2f/"
    "opt_env/utils/opt_utils.py#L19-L79"
)


def configure_eiil_options(args, *, discover=True):
    """Shared CLI defaults. Old replay is allowed, old discovery is not implicit."""
    historical=args.point_protocol=="legacy"
    defaults={"env_num":3 if historical else ORIGINAL_EIIL_ENV_NUM,
              "eiil_steps":50 if historical else ORIGINAL_EIIL_STEPS,
              "eiil_lr":.1 if historical else ORIGINAL_EIIL_LR,
              "eiil_balance":1. if historical else 0.}
    for name,value in defaults.items():
        if getattr(args,name,None) is None:
            setattr(args,name,value)
    if args.env_num<2 or (historical and args.env_num!=3):
        raise ValueError("legacy EIIL uses K=3; every environment model needs K>=2")
    if (discover and not historical and
            (args.env_num!=ORIGINAL_EIIL_ENV_NUM or args.eiil_balance!=0.)):
        raise ValueError("original EIIL discovery is exactly K=2 with --eiil-balance 0")
    if (args.eiil_steps<1 or not math.isfinite(args.eiil_lr) or args.eiil_lr<=0.
            or not math.isfinite(args.eiil_balance) or args.eiil_balance<0.):
        raise ValueError("EIIL requires positive steps/LR and a finite nonnegative balance weight")
    return args


def _forecast_shape(prediction, target):
    if (not hasattr(prediction, "shape") or not hasattr(target, "shape")
            or len(prediction.shape) != 3 or tuple(prediction.shape) != tuple(target.shape)):
        raise ValueError("EIIL forecast and target must have matching [N,T,C] shapes")
    shape = tuple(map(int, prediction.shape))
    if min(shape) < 1:
        raise ValueError("EIIL forecast dimensions must be nonempty")
    return shape


def _as_forecast_chunk(value, start, stop, *, device, dtype):
    value = value[start:stop]
    if torch.is_tensor(value):
        return value.detach().to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


@torch.no_grad()
def scalar_mse_statistics(prediction, target, *, device="cpu", dtype=torch.float32,
                          chunk_size=64, max_chunk_elements=2_000_000):
    """Exact MSE coefficients around w=1 for each complete [T,C] window."""
    n, horizon, channels = _forecast_shape(prediction, target)
    if min(int(chunk_size), int(max_chunk_elements)) < 1:
        raise ValueError("EIIL chunk limits must be positive")
    batch = max(1, min(int(chunk_size), int(max_chunk_elements)//(horizon*channels)))
    device = torch.device(device)
    mse, cross, power = [torch.empty(n, device=device, dtype=dtype) for _ in range(3)]
    for start in range(0, n, batch):
        stop = min(start+batch, n)
        p = _as_forecast_chunk(prediction,start,stop,device=device,dtype=dtype)
        y = _as_forecast_chunk(target,start,stop,device=device,dtype=dtype)
        if not torch.isfinite(p).all() or not torch.isfinite(y).all():
            raise ValueError("EIIL TRAIN forecasts and targets must be finite")
        error = p-y
        mse[start:stop] = error.square().mean((1,2))
        cross[start:stop] = (error*p).mean((1,2))
        power[start:stop] = p.square().mean((1,2))
    if not all(torch.isfinite(value).all() for value in (mse,cross,power)):
        raise FloatingPointError("nonfinite EIIL scalar MSE statistics")
    return (mse,cross,power), batch


def scalar_mse_at_probe(statistics, probe):
    mse, cross, power = statistics
    delta = probe-1.
    return mse+2.*delta*cross+delta.square()*power


def original_eiil_penalty(sample_loss, probe, assignment_logits):
    """Author-style mean(q*loss), probe autodiff, and binary soft assignment."""
    if (sample_loss.ndim!=1 or assignment_logits.shape!=sample_loss.shape
            or probe.ndim!=0 or not probe.requires_grad):
        raise ValueError("EIIL needs one loss/logit per window and a scalar differentiable probe")
    first = assignment_logits.sigmoid()
    gradients = torch.stack([
        torch.autograd.grad((sample_loss*weight).mean(),probe,create_graph=True)[0]
        for weight in (first,1.-first)
    ])
    return gradients.square().mean(), gradients


def fixed_reference_probe_gradients(sample_gradient, logits, reference_sum, reference_count):
    """Exact joint probe gradients with frozen reference memberships."""
    first = logits.sigmoid()
    sums = torch.stack(((sample_gradient * first).sum(), (sample_gradient * (1. - first)).sum()))
    return (reference_sum + sums) / (reference_count + len(sample_gradient))


def fit_fixed_reference_assignments(sample_gradient, reference_sum, reference_count, *,
                                    steps, lr, seed, device="cpu"):
    """Update only new rows, keeping the two reference environment contributions fixed."""
    gradient = torch.as_tensor(sample_gradient, dtype=torch.float32, device=device).detach()
    reference_sum = torch.as_tensor(reference_sum, dtype=gradient.dtype, device=device).detach()
    if (gradient.ndim != 1 or not len(gradient) or reference_sum.shape != (2,)
            or not torch.isfinite(gradient).all() or not torch.isfinite(reference_sum).all()
            or min(reference_count, steps) < 1 or not math.isfinite(lr) or lr <= 0):
        raise ValueError("invalid anchored scalar EIIL inputs")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.enable_grad():
        logits = torch.randn(len(gradient), generator=generator).to(device).requires_grad_()
        optimizer = torch.optim.Adam([logits], lr=lr)
        for _ in range(steps):
            gradients = fixed_reference_probe_gradients(gradient, logits, reference_sum, reference_count)
            optimizer.zero_grad(set_to_none=True)
            (-gradients.square().mean()).backward(inputs=[logits])
            optimizer.step()
    with torch.no_grad():
        gradients = fixed_reference_probe_gradients(gradient, logits, reference_sum, reference_count)
        first = logits.sigmoid()
        q = torch.stack((first, 1. - first), dim=1)
    if not torch.isfinite(q).all() or not torch.isfinite(gradients).all():
        raise FloatingPointError("nonfinite fixed-reference EIIL result")
    return q.cpu().numpy(), gradients.cpu().numpy()


def fit_original_eiil(prediction, target, *, steps=ORIGINAL_EIIL_STEPS,
                      lr=ORIGINAL_EIIL_LR, seed=2021, env_num=ORIGINAL_EIIL_ENV_NUM,
                      balance_weight=0., source_split="train", sample_id=None,
                      device="cpu", chunk_size=64, max_chunk_elements=2_000_000):
    """Infer soft Q[N,2] from frozen reference predictions on TRAIN only."""
    if str(source_split).lower()!="train":
        raise ValueError("original EIIL teacher is TRAIN-only")
    if int(env_num)!=ORIGINAL_EIIL_ENV_NUM or float(balance_weight)!=0.:
        raise ValueError("original EIIL requires exactly two environments and no balance penalty")
    shape=_forecast_shape(prediction,target)
    statistics,batch=scalar_mse_statistics(prediction,target,device=device,dtype=torch.float32,
        chunk_size=chunk_size,max_chunk_elements=max_chunk_elements)
    return fit_original_eiil_from_statistics(statistics,shape,steps=steps,lr=lr,seed=seed,
        env_num=env_num,balance_weight=balance_weight,source_split=source_split,
        sample_id=sample_id,device=device,chunk_size_effective=batch)


def fit_original_eiil_from_statistics(statistics,forecast_shape,*,steps=ORIGINAL_EIIL_STEPS,
        lr=ORIGINAL_EIIL_LR,seed=2021,env_num=ORIGINAL_EIIL_ENV_NUM,balance_weight=0.,
        source_split="train",sample_id=None,device="cpu",chunk_size_effective=1):
    """The same optimizer for statistics streamed directly from frozen A0 batches."""
    if str(source_split).lower()!="train":
        raise ValueError("original EIIL teacher is TRAIN-only")
    if int(env_num)!=ORIGINAL_EIIL_ENV_NUM or float(balance_weight)!=0.:
        raise ValueError("original EIIL requires exactly two environments and no balance penalty")
    if int(steps)<1 or not math.isfinite(lr) or float(lr)<=0.:
        raise ValueError("EIIL requires positive steps and a finite positive LR")
    if len(forecast_shape)!=3 or min(forecast_shape)<1:
        raise ValueError("EIIL statistics need the original [N,T,C] forecast shape")
    n,horizon,channels=map(int,forecast_shape)
    if sample_id is not None:
        ids=np.asarray(sample_id)
        if (ids.shape!=(n,) or ids.dtype.kind not in "iu" or np.any(ids<0)
                or np.any(ids[1:]<=ids[:-1])):
            raise ValueError("EIIL sample_id must be ordered, unique TRAIN window IDs")
    device=torch.device(device)
    # The reference experiment uses float32 A0 forecasts and standard-normal
    # CPU RNG initialization before moving the logits to the training device.
    if len(statistics)!=3:
        raise ValueError("EIIL needs per-window MSE, cross and power statistics")
    statistics=tuple(torch.as_tensor(value,dtype=torch.float32,device=device).detach() for value in statistics)
    if any(value.shape!=(n,) or not torch.isfinite(value).all() for value in statistics):
        raise ValueError("nonfinite or misaligned EIIL scalar statistics")
    generator=torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.enable_grad():
        probe=torch.ones((),device=device,dtype=torch.float32,requires_grad=True)
        logits=torch.randn(n,generator=generator,dtype=torch.float32).to(device).requires_grad_()
        optimizer=torch.optim.Adam([logits],lr=float(lr))
        trace=[]
        for step in range(int(steps)+1):
            loss=scalar_mse_at_probe(statistics,probe)
            objective,gradients=original_eiil_penalty(loss,probe,logits)
            if step%100==0 or step==int(steps):
                value=float(objective.detach())
                if not math.isfinite(value):
                    raise FloatingPointError("nonfinite original EIIL objective")
                trace.append({"step":step,"objective":value})
            if step==int(steps):
                break
            optimizer.zero_grad(set_to_none=True)
            # The fixed probe is differentiated through, but it is not updated.
            (-objective).backward(inputs=[logits])
            optimizer.step()
    with torch.no_grad():
        first=logits.sigmoid()
        q=torch.stack([first,1.-first],dim=1).cpu().numpy()
    if (not np.isfinite(q).all() or np.any(q<0.) or not np.allclose(q.sum(1),1.,atol=1e-6)
            or not torch.isfinite(gradients).all() or float(probe.detach())!=1.):
        raise FloatingPointError("invalid original EIIL probabilities or fixed probe")
    # The original implementation thresholds p>0.5 for hard environment
    # records. Keep Q soft for FPEM's Router; hard labels are diagnostic only.
    hard=(q[:,0]<=.5).astype(np.int64)
    mass=q.astype(np.float64).mean(0)
    info={"protocol":ORIGINAL_EIIL_PROTOCOL,"gradient_type":ORIGINAL_EIIL_GRADIENT_TYPE,
          "source_code":ORIGINAL_EIIL_SOURCE,"source_split":"TRAIN_only","sample_count":n,
          "forecast_shape":[n,horizon,channels],"calibration_shape":[],"probe":"scalar fixed at 1",
          "probe_value":float(probe.detach()),"loss":"forecast MSE averaged across T,C",
          "initialization":"one standard_normal logit per window","parameterization":"sigmoid_complement",
          "env_num":ORIGINAL_EIIL_ENV_NUM,"steps":int(steps),"lr":float(lr),"seed":int(seed),
          "optimizer":"Adam","dtype":"float32","balance_weight":0.,"entropy_weight":0.,
          "normalization":"total TRAIN windows N (not environment mass)",
          "objective":"mean_k square(autograd_w(mean_i(q_ik*MSE_i(w))))",
          "update":"autograd probe gradient then backpropagate negative objective to assignment logits",
          "chunk_size_effective":int(chunk_size_effective),"environment_mass_fraction":mass.tolist(),
          "hard_counts":np.bincount(hard,minlength=2).tolist(),
          "environment_gradients":gradients.detach().cpu().tolist(),
          "final_objective":trace[-1]["objective"],"trace":trace}
    return q,info
