"""One conditional residual Flow with a factor-conditioned low-rank Gaussian prior."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .probability_heads import JointResidualVelocity


class FactorConditionedResidualFlow(nn.Module):
    """Single Flow; the same signed factors condition both prior and velocity.

    The initial covariance is sigma0^2 I + W diag(a^2) W^T.  The signed
    factors are used in the sampled low-rank noise realization, while the
    covariance itself depends only on their squared magnitudes.
    """
    def __init__(
        self,
        feature_dim: int,
        factor_dim: int,
        channels: int,
        pred_len: int,
        patch_len: int = 16,
        condition_dim: int = 64,
        hidden_dim: int = 64,
        sigma0: float = 0.1,
        factor_condition_scale=None,
    ):
        super().__init__()
        if min(int(feature_dim), int(factor_dim), int(channels), int(pred_len),
               int(patch_len), int(condition_dim), int(hidden_dim)) < 1:
            raise ValueError("Flow dimensions must be positive")
        if not math.isfinite(float(sigma0)) or float(sigma0) <= 0:
            raise ValueError("sigma0 must be positive and finite")
        self.feature_dim = int(feature_dim)
        self.factor_dim = int(factor_dim)
        self.channels = int(channels)
        self.pred_len = int(pred_len)
        self.patch_len = int(patch_len)
        self.condition_dim = int(condition_dim)
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("sigma0", torch.tensor(float(sigma0)))
        factor_scale = (torch.ones(self.factor_dim, dtype=torch.float32)
                        if factor_condition_scale is None else
                        torch.as_tensor(factor_condition_scale, dtype=torch.float32).reshape(-1))
        if (factor_scale.shape != (self.factor_dim,) or not torch.isfinite(factor_scale).all()
                or (factor_scale <= 0).any()):
            raise ValueError("factor_condition_scale must be positive finite [factor_dim]")
        self.register_buffer("factor_condition_scale", factor_scale)
        self.condition_encoder = nn.Sequential(
            nn.Linear(self.feature_dim + self.factor_dim, self.condition_dim),
            nn.LayerNorm(self.condition_dim),
            nn.GELU(),
            nn.Linear(self.condition_dim, self.condition_dim),
            nn.GELU(),
        )
        # Each factor owns one output-space noise direction, not one Flow expert.
        self.W_epsilon = nn.Parameter(torch.empty(
            self.channels * self.pred_len, self.factor_dim
        ))
        nn.init.normal_(self.W_epsilon, mean=0.0,
                        std=1.0 / math.sqrt(self.channels * self.pred_len))
        self.velocity = JointResidualVelocity(self.condition_dim, hidden=self.hidden_dim)

    def config(self):
        return {
            "feature_dim": self.feature_dim,
            "factor_dim": self.factor_dim,
            "channels": self.channels,
            "pred_len": self.pred_len,
            "patch_len": self.patch_len,
            "condition_dim": self.condition_dim,
            "hidden_dim": self.hidden_dim,
            "sigma0": float(self.sigma0.detach().cpu()),
            "factor_condition_scale": self.factor_condition_scale.detach().cpu().tolist(),
        }

    def _validate(self, features, factors):
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError("history features must be [B,feature_dim]")
        if factors.ndim != 2 or factors.shape != (len(features), self.factor_dim):
            raise ValueError("factors must be [B,factor_dim]")
        if not torch.isfinite(features).all() or not torch.isfinite(factors).all():
            raise ValueError("Flow conditions must be finite")

    def _condition(self, features, factors):
        self._validate(features, factors)
        normalized_factors = factors / self.factor_condition_scale.to(dtype=factors.dtype)
        global_condition = self.condition_encoder(torch.cat((features, normalized_factors), dim=-1))
        patches = math.ceil(self.pred_len / self.patch_len)
        return global_condition[:, None, None, :].expand(
            -1, self.channels, patches, -1
        )

    def sample_prior(self, factors, num_samples=1, generator=None):
        """Draw [B,S,C,T] from the factor-conditioned Gaussian base."""
        if factors.ndim != 2 or factors.shape[1] != self.factor_dim:
            raise ValueError("factors must be [B,factor_dim]")
        b = len(factors)
        shape = (b, int(num_samples), self.channels, self.pred_len)
        xi0 = torch.randn(shape, device=factors.device, dtype=factors.dtype,
                          generator=generator)
        xi_factor = torch.randn(
            (b, int(num_samples), self.factor_dim),
            device=factors.device, dtype=factors.dtype, generator=generator
        )
        weighted = factors[:, None, :] * xi_factor
        low_rank = torch.einsum("dm,bsm->bsd", self.W_epsilon, weighted)
        low_rank = low_rank.reshape(b, int(num_samples), self.channels, self.pred_len)
        return self.sigma0.to(dtype=factors.dtype) * xi0 + low_rank

    def training_loss(self, features, factors, target_residual):
        """Conditional Flow Matching with z_t=(1-t)z_0+t epsilon."""
        self._validate(features, factors)
        if target_residual.shape != (
            len(features), self.channels, self.pred_len
        ):
            raise ValueError("target residual must be [B,C,T]")
        z0 = self.sample_prior(factors, num_samples=1)[:, 0]
        tau = torch.rand(
            (len(features), 1, 1), device=target_residual.device,
            dtype=target_residual.dtype
        )
        mixed = (1.0 - tau) * z0 + tau * target_residual
        condition = self._condition(features, factors)
        velocity = self.velocity(
            mixed[:, None], tau[:, None, None], condition, self.patch_len
        )[:, 0]
        target_velocity = target_residual - z0
        loss = F.mse_loss(velocity, target_velocity)
        return loss, {
            "factor_conditioned_flow_matching": loss.detach(),
            "prior_sample_rms": z0.square().mean().sqrt().detach(),
        }

    @torch.no_grad()
    def sample(self, features, factors, num_samples=100, generator=None,
               chunk_size=8, steps=12):
        """Draw residual trajectories [B,S,C,T] with one shared velocity field."""
        self._validate(features, factors)
        if int(num_samples) < 1 or int(chunk_size) < 1 or int(steps) < 1:
            raise ValueError("num_samples, chunk_size and steps must be positive")
        condition = self._condition(features, factors)
        parts = []
        for start in range(0, int(num_samples), int(chunk_size)):
            count = min(int(chunk_size), int(num_samples) - start)
            residual = self.sample_prior(factors, count, generator=generator)
            for step in range(int(steps)):
                tau = (step + 0.5) / float(steps)
                residual = residual + self.velocity(
                    residual, tau, condition, self.patch_len
                ) / float(steps)
            parts.append(residual)
        return torch.cat(parts, dim=1)
