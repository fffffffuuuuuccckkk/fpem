"""Training-only environment confidence for an ordinary linear point correction."""
from __future__ import annotations

import torch
from torch import nn

from models.predictive_env.entropy_weighted_r3 import (
    normalized_environment_entropy, validate_environment_probabilities,
)
from models.predictive_env.environment_guided import conditional_weights, full_train_risk


class LinearVariationCorrection(nn.Linear):
    """One shared affine map [history features] -> [future correction]."""

    def __init__(self, input_dim, horizon, exog_dim=0):
        super().__init__(input_dim, horizon)
        self.config = {"input_dim": input_dim, "horizon": horizon, "exog_dim": exog_dim}
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


def environment_confidence(q):
    """Normalized Shannon concentration of frozen TRAIN soft assignments."""
    q = validate_environment_probabilities(q)
    c = 1 - normalized_environment_entropy(q)
    return c.masked_fill((q == q[:, :1]).all(dim=-1), 0)


def confidence_variation_loss(delta, target_residual, q, mass, train_size, *,
                              balance, center, shrinkage, center_loss=None):
    """Confidence-weighted fit and shrinkage, balanced risk and center alignment."""
    q = validate_environment_probabilities(q).to(delta)
    if delta.ndim != 3 or not len(delta) or delta.shape != target_residual.shape or len(q) != len(delta):
        raise ValueError("expected aligned [B,T,C] corrections and TRAIN soft assignments")
    residual = target_residual.detach() - delta
    window_mse = residual.square().mean((1, 2))
    c = environment_confidence(q).to(delta)
    fit = (c * window_mse).mean()
    shrink = ((1 - c) * delta.square().mean((1, 2))).mean()
    balanced = full_train_risk(window_mse, q, mass, train_size)
    # Production passes exact full-TRAIN centers evaluated at the current head.
    if center_loss is None:
        center_loss = (conditional_weights(q).T @ residual.flatten(1)).square().mean()
    total = fit + shrinkage * shrink + balance * balanced + center * center_loss
    return total, {
        "residual_mse": window_mse.mean().detach(),
        "confidence_fit": fit.detach(),
        "confidence_shrinkage": shrink.detach(),
        "environment_balanced_mse": balanced.detach(),
        "environment_center_mse": center_loss.detach(),
    }
