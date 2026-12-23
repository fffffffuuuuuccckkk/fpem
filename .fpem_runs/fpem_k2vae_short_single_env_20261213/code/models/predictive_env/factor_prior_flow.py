"""Single residual Flow with a predictive-factor-conditioned Gaussian prior."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.predictive_env.probability_heads import FlowResidualHead


class FactorPriorResidualFlow(FlowResidualHead):
    """Use signed factors in the velocity and squared magnitudes in covariance.

    The history condition supplied by the caller includes the same fixed
    factor vector used to construct the prior. Each noise direction spans
    the full multichannel forecast.
    """

    def __init__(self, dim, pred_len, channels, factor_dim, patch_len=16, noise_floor=1.0):
        if min(dim, pred_len, channels, factor_dim, patch_len) < 1:
            raise ValueError("Flow dimensions, factor count and patch length must be positive")
        if not math.isfinite(noise_floor) or noise_floor <= 0:
            raise ValueError("factor noise floor must be positive and finite")
        super().__init__(dim, pred_len, patch_len)
        self.channels = channels
        self.factor_dim = factor_dim
        self.noise_floor = float(noise_floor)
        # A small nonzero initialization makes the low-rank prior trainable
        # from the first CFM batch.
        self.noise_basis = nn.Parameter(torch.empty(factor_dim, channels, pred_len))
        nn.init.normal_(self.noise_basis, std=.02)

    def config(self):
        return {"dim":self.dim, "pred_len":self.pred_len, "channels":self.channels,
                "factor_dim":self.factor_dim, "patch_len":self.patch_len, "noise_floor":self.noise_floor}

    def _check_inputs(self, condition, point, scale, factors):
        if point.ndim != 3 or point.shape[1:] != (self.pred_len, self.channels) or not len(point):
            raise ValueError("point must contain complete [B,T,C] trajectories")
        if (condition.shape != (len(point),self.channels,self.patches,self.dim)
                or factors.shape != (len(point),self.factor_dim)
                or scale.shape != (len(point),1,self.channels) or (scale <= 0).any()):
            raise ValueError("misaligned history condition, factor vectors or residual scales")

    def initial_noise(self, factors, draws, generator=None):
        """Draw z_0 in [B,S,C,T] using a diagonal plus low-rank factorization."""
        factors = factors.detach()
        if factors.ndim != 2 or factors.shape[-1] != self.factor_dim or draws < 1:
            raise ValueError("expected [B,M] factors and a positive draw count")
        options = {"device":factors.device, "dtype":factors.dtype, "generator":generator}
        isotropic = torch.randn(len(factors),draws,self.channels,self.pred_len,**options)
        directional = torch.randn(len(factors),draws,self.factor_dim,**options) * factors[:,None,:]
        low_rank = torch.einsum("bsm,mct->bsct",directional,self.noise_basis)
        return self.noise_floor * isotropic + low_rank

    def training_loss(self, condition, point, truth, scale, factors):
        condition,point,truth,scale,factors = (value.detach() for value in (condition,point,truth,scale,factors))
        self._check_inputs(condition,point,scale,factors)
        if point.shape != truth.shape:
            raise ValueError("point and truth must have the same trajectory shape")
        target = self.residual_target(point,truth,scale)
        initial = self.initial_noise(factors,1)[:,0]
        time = torch.rand(len(point),1,1,device=point.device,dtype=point.dtype)
        mixed = (1-time)*initial + time*target
        velocity = self.velocity(mixed[:,None],time[:,None,None],condition,self.patch_len)[:,0]
        loss = F.mse_loss(velocity,target-initial)
        return loss, {"cfm":loss.detach()}

    @torch.no_grad()
    def sample(self, condition, point, scale, factors, num_samples, generator, chunk_size=10, steps=12):
        self._check_inputs(condition,point,scale,factors)
        if min(num_samples,chunk_size,steps) < 1:
            raise ValueError("positive draw count, chunk size and number of steps required")
        paths = []
        for start in range(0,num_samples,chunk_size):
            draws = min(chunk_size,num_samples-start)
            initial = self.initial_noise(factors,draws,generator)
            paths.append(self.decode_residual(self.integrate(initial,condition,steps),point,scale))
        return {"y_samples":torch.cat(paths,dim=1)}
