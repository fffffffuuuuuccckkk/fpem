"""Sample-level soft environment weighting of R3.

Collision uses q², concentration uses C(q)*q; neither renormalizes weights.
The original entropy loss is available as a historical comparison.
"""
from __future__ import annotations

import math

import torch

R3_WEIGHTINGS=("entropy","collision","concentration")


def validate_environment_probabilities(q):
    """Validate sample-level q without evaluating Shannon entropy."""
    if not isinstance(q, torch.Tensor):
        q = torch.as_tensor(q)
    q = q.detach().float()
    if (q.ndim != 2 or q.shape[-1] < 2 or not torch.isfinite(q).all()
            or (q < 0).any() or not torch.allclose(
                q.sum(-1), torch.ones_like(q[:, 0]), rtol=1e-5, atol=1e-5)):
        raise ValueError("q must be normalized sample probabilities [B,K], K>=2")
    return q


def normalized_square_concentration(q):
    """[B] normalized collision mass, exactly zero on uniform rows and one on one-hot."""
    p=validate_environment_probabilities(q)
    k=p.shape[-1]
    value=((k*p.double().square().sum(-1)-1.)/(k-1.)).clamp(0.,1.).to(p.dtype)
    value=torch.where((p==p[:,:1]).all(-1),torch.zeros_like(value),value)
    return torch.where((p==1.).any(-1),torch.ones_like(value),value)


def effective_correction_weights(q, weighting="entropy"):
    """Return q, unnormalized q², or normalized concentration times q."""
    probabilities = validate_environment_probabilities(q)
    if weighting == "entropy":
        return probabilities
    if weighting == "collision":
        return probabilities.square()
    if weighting == "concentration":
        return normalized_square_concentration(probabilities)[:,None]*probabilities
    raise ValueError(f"r3_weighting must be one of {R3_WEIGHTINGS}")


def normalized_environment_entropy(q):
    """[B,K] probabilities -> [B], computed in FP32 (detached)."""
    q = validate_environment_probabilities(q)
    return (-(q * q.clamp_min(1e-12).log()).sum(-1) / math.log(q.shape[-1])).clamp(0, 1)


def entropy_weighted_r3_loss(correction, invariant, truth, q, lambda_r=1.0):
    """All forecasts [B,T,C], q [B,K]. Only correction has gradients."""
    if not math.isfinite(lambda_r) or lambda_r < 0:
        raise ValueError("lambda_r must be finite and nonnegative")
    if correction.ndim != 3 or correction.shape != invariant.shape or correction.shape != truth.shape:
        raise ValueError("expected matching [B,T,C] tensors")
    if len(q) != len(correction):
        raise ValueError("q and forecast batch sizes differ")
    u = normalized_environment_entropy(q).to(correction.device)
    correction = correction.float()
    mse = (invariant.detach().float() + correction - truth.detach().float()).square().mean((1, 2))
    energy = correction.square().mean((1, 2))
    prediction = ((1 - u) * mse).mean()
    shrinkage = (u * energy).mean()
    return prediction + lambda_r * shrinkage, {
        "mse": mse.mean().detach(), "environment_entropy": u.mean().detach(),
        "weighted_prediction": prediction.detach(), "weighted_shrinkage": shrinkage.detach(),
        "correction_energy": energy.mean().detach(),
    }


def collision_r3_loss(correction, invariant, truth, q):
    """Plain MSE on an already probability-weighted correction, no Shannon gate."""
    if (correction.ndim != 3 or correction.shape != invariant.shape
            or correction.shape != truth.shape):
        raise ValueError("expected matching [B,T,C] tensors")
    probabilities = validate_environment_probabilities(q).to(correction.device)
    if len(probabilities) != len(correction):
        raise ValueError("q and forecast batch sizes differ")
    prediction = invariant.detach().float() + correction.float()
    error = prediction-truth.detach().float()
    loss = error.square().mean()
    return loss, {"mse":loss.detach(),
                  "collision_probability":probabilities.square().sum(-1).mean().detach(),
                  "normalized_square_concentration":normalized_square_concentration(probabilities).mean().detach(),
                  "correction_energy":correction.float().square().mean().detach()}
