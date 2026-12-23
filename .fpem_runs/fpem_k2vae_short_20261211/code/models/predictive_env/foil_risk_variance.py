"""FOIL-style first-order invariant risk for FPEM's frozen soft environments.

The released FOIL trainer uses mean log(1+squared error) plus a variance of
centered-future shape errors over selected *hard* groups. Here the shape-loss
risk is averaged separately under each EIIL soft assignment, and the
population variance is taken across these risks (the cross-environment
interpretation in Eq. 10). This is a soft-EIIL adaptation, not a reproduction
of FOIL's environment inference or literal hard-group variance routine.
"""
from __future__ import annotations

import torch

FOIL_OBJECTIVE="foil_risk_variance"
FOIL_SOURCE="https://github.com/AdityaLab/FOIL/tree/601c54a054906479cc3b2a38e19459af89a44622/Informer%2BFOIL"


def foil_weight_schedule(dataset, pred_len):
    """Use the released two-stage coefficients; Exchange-96 is the long-task fallback.

    The original loop is zero-based and uses `epoch <= start_epoch` for the
    first stage. No weight is searched on TRAIN, VAL or TEST.
    """
    d=str(dataset).lower().replace("_", "").replace("-", "")
    h=int(pred_len)
    key=(d,h)
    profiles={
        ("ili",4):("ILI-Pred4-1.py",.8,.2,.7,.3,10,30),
        ("ili",12):("ILI-Pred12-1.py",.8,.2,.6,.4,3,10),
        ("exchangerate",24):("Exchange-Pred24-1.py",.9,.1,.8,.2,5,10),
        ("exchangerate",96):("Exchange-Pred96-1.py",.8,.2,.7,.3,10,30),
    }
    if d=="exchange": key=("exchangerate",h)
    if d=="illness": key=("ili",h)
    matched=key in profiles
    name,avg1,var1,avg2,var2,switch,epochs=profiles.get(key,profiles[("exchangerate",96)])
    return {"source":FOIL_SOURCE+"/"+name,"source_profile":name,"exact_dataset_horizon_match":matched,
            "avg1":avg1,"var1":var1,"avg2":avg2,"var2":var2,"start_epoch_zero_based":switch,
            "max_epochs":epochs,"patience":10}


def foil_epoch_weights(schedule, epoch_zero_based):
    if int(epoch_zero_based)<0: raise ValueError("epoch must be zero-based and nonnegative")
    stage="1" if int(epoch_zero_based)<=schedule["start_epoch_zero_based"] else "2"
    return schedule["avg"+stage],schedule["var"+stage]


def foil_window_losses(prediction,target):
    if prediction.ndim!=3 or prediction.shape!=target.shape:
        raise ValueError("FOIL forecasts and targets must match [B,T,C]")
    error=(prediction-target.detach()).square()
    # The author's shape penalty removes each variable's future time-mean.
    shape_pred=prediction-prediction.mean(1,keepdim=True).detach()
    shape_true=target.detach()-target.detach().mean(1,keepdim=True)
    return torch.log1p(error).mean((1,2)),(shape_pred-shape_true).square().mean((1,2)),error.mean((1,2))


def foil_risk_variance_objective(prediction,target,q,w_avg,w_var):
    """First-order weighted mean risk + variance of soft environment shape risks."""
    q=q.detach().to(device=prediction.device,dtype=prediction.dtype)
    if q.ndim!=2 or q.shape[0]!=len(prediction) or q.shape[1]<2:
        raise ValueError("FOIL soft environments require [B,K] with K>=2")
    avg,shape,mse=foil_window_losses(prediction,target)
    mass=q.sum(0); valid=mass>1e-8
    risks=(q*shape[:,None]).sum(0)/mass.clamp_min(1e-8)
    penalty,_=foil_variance_from_risks(risks,valid)
    avg=avg.mean()
    return w_avg*avg+w_var*penalty,avg,penalty,mse.mean()


def foil_variance_from_risks(risks,valid):
    """Variance across nonempty environments and its derivative w.r.t. risks."""
    valid=valid.to(risks.dtype)
    count=valid.sum().clamp_min(1.)
    centered=risks-(risks*valid).sum()/count
    return (centered.square()*valid).sum()/count,2.*centered*valid/count
