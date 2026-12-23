"""Soft TRAIN environments supervise losses for models with environment-free inference."""
from __future__ import annotations

import math

import torch
from torch import nn

from models.predictive_env.entropy_weighted_r3 import validate_environment_probabilities
from models.predictive_env.probability_heads import FlowResidualHead


def full_train_risk(per_window_loss, q, mass, train_size):
    """Uniform-minibatch estimate of the equally weighted full-TRAIN risks."""
    q = validate_environment_probabilities(q).to(per_window_loss)
    mass = torch.as_tensor(mass, device=q.device, dtype=q.dtype).detach()
    if (per_window_loss.shape != (len(q),) or train_size < len(q)
            or mass.shape != (q.shape[1],) or not torch.isfinite(mass).all()
            or (mass < 0).any() or not torch.isclose(mass.sum(), mass.new_tensor(train_size), rtol=1e-5)
            or ((mass == 0) & (q.sum(0) > 0)).any()):
        raise ValueError("provide sample losses and the full TRAIN environment masses")
    # Multiplying each sample by its contribution to every environment keeps
    # the estimate consistent across batches with different environment mixes.
    weight = (q / mass.clamp_min(1e-12)).sum(-1) * (train_size / q.shape[1])
    return (weight * per_window_loss).mean()


def conditional_weights(q):
    mass = q.sum(0)
    active = mass > 0
    return q[:, active] / mass[active].clamp_min(1e-12)


def variation_loss(delta, target_residual, q, mass, train_size, *, balance, center):
    """The center is estimated separately at each future position and channel."""
    q = validate_environment_probabilities(q).to(delta)
    if delta.ndim != 3 or not len(delta) or len(q) != len(delta) or delta.shape != target_residual.shape:
        raise ValueError("matched [B,T,C] correction and target residuals are required")
    residual = target_residual.detach() - delta
    per_window = residual.square().mean((1, 2))
    mse = per_window.mean()
    balanced = full_train_risk(per_window, q, mass, train_size)
    center_mse = (conditional_weights(q).T @ residual.flatten(1)).square().mean()
    total = mse + balance * balanced + center * center_mse
    return total, {"residual_mse":mse.detach(), "environment_balanced_mse":balanced.detach(),
                   "environment_center_mse":center_mse.detach()}


class SharedVariationCorrection(nn.Module):
    """One history-based linear residual head using the existing tanh gate."""

    def __init__(self, input_dim, horizon, exog_dim=0):
        super().__init__()
        self.config = {"input_dim":int(input_dim), "horizon":int(horizon), "exog_dim":int(exog_dim)}
        self.linear = nn.Linear(input_dim, horizon)
        self.g = nn.Parameter(torch.tensor(.1))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, design):
        return self.g.tanh() * self.linear(design)


def history_exog_summary(marks):
    """Use the encoder-side mean and last observation of known covariates."""
    if marks.ndim != 3 or marks.shape[1] < 1:
        raise ValueError("historical marks must be [B,L,D]")
    return torch.cat((marks.mean(1), marks[:, -1]), dim=-1)


def residual_projection(channels, horizon, dimension, seed, device):
    """A fixed Gaussian projection, used solely by the training MMD term."""
    full = channels * horizon
    if dimension >= full:
        return None
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((full, dimension), generator=generator).to(device) / (full ** .5)


def soft_environment_mmd(real, generated, q, projection=None):
    """Average the within-environment weighted empirical RBF MMD squared."""
    if real.ndim != 3 or real.shape != generated.shape or len(real) != len(q):
        raise ValueError("MMD requires aligned multivariate residual trajectories")
    x = real.detach().flatten(1)
    y = generated.flatten(1)
    if projection is not None:
        x, y = x @ projection, y @ projection

    def squared_distance(a, b):
        return (a.square().sum(1, keepdim=True) + b.square().sum(1) - 2 * (a @ b.T)).clamp_min(0.)

    dxx = squared_distance(x, x)
    off_diagonal = dxx[dxx > 0]
    bandwidth = off_diagonal.detach().median().clamp_min(1e-6) if len(off_diagonal) else x.new_tensor(1.)
    kxx = (-.5 * dxx / bandwidth).exp()
    kyy = (-.5 * squared_distance(y, y) / bandwidth).exp()
    kxy = (-.5 * squared_distance(x, y) / bandwidth).exp()
    weights = conditional_weights(validate_environment_probabilities(q).to(x))
    return ((weights * ((kxx + kyy - kxy - kxy.T) @ weights)).sum(0)).clamp_min(0.).mean()


class EnvironmentGuidedResidualFlow(FlowResidualHead):
    """An ordinary Gaussian-origin CFM with optional TRAIN-only supervision."""

    def __init__(self, dim, pred_len, patch_len=16, *, time_correlation=0.):
        super().__init__(dim, pred_len, patch_len)
        if not 0. <= time_correlation < 1.:
            raise ValueError("prior time correlation must be in [0, 1)")
        self.time_correlation = time_correlation
        lags = torch.arange(pred_len)
        factor = (torch.linalg.cholesky(time_correlation ** (lags - lags[:, None]).abs())
                  if time_correlation else None)
        self.register_buffer("temporal_noise_factor", factor, persistent=False)

    def config(self):
        result = {"dim":self.dim, "pred_len":self.pred_len, "patch_len":self.patch_len}
        if self.time_correlation:
            result["time_correlation"] = self.time_correlation
        return result

    def initial_noise(self, white_noise):
        if self.temporal_noise_factor is None:
            return white_noise
        return white_noise @ self.temporal_noise_factor.to(white_noise).T

    def training_loss(self, condition, point, truth, scale, q, *, train_env_mass, train_size,
                      balance=.1, mmd=0., mmd_steps=2, projection=None, embedding=None, distill=0.,
                      objective="additive"):
        if objective not in ("additive", "convex"):
            raise ValueError("environment-guided Flow objective must be additive or convex")
        if objective=="convex" and (not math.isfinite(balance) or not 0. <= balance <= 1. or distill != 0.):
            raise ValueError("convex CFM requires balance in [0,1] and no embedding distillation")
        condition, point, truth, scale = (value.detach() for value in (condition, point, truth, scale))
        if point.ndim != 3 or not len(point):
            raise ValueError("point must contain complete [B,T,C] trajectories")
        b, h, c = point.shape
        q = validate_environment_probabilities(q).to(point)
        if (q.shape[0] != b or h != self.pred_len or condition.shape != (b, c, self.patches, self.dim)
                or point.shape != truth.shape or scale.shape != (b, 1, c)
                or (scale <= 0).any()):
            raise ValueError("Flow needs aligned whole-window residuals and history conditions")
        target = self.residual_target(point, truth, scale)
        initial = self.initial_noise(torch.randn_like(target))
        time = torch.rand((b, 1, 1), device=point.device, dtype=point.dtype)
        mixed = (1 - time) * initial + time * target
        velocity = self.velocity(mixed[:, None], time[:, None, None], condition, self.patch_len)[:, 0]
        desired = target - initial
        per_window = (velocity - desired).square().mean((1, 2))
        cfm = per_window.mean()
        balanced = full_train_risk(per_window, q, train_env_mass, train_size)
        loss = ((1. - balance) * cfm + balance * balanced if objective=="convex"
                else cfm + balance * balanced)
        info = {"cfm":cfm.detach(), "environment_balanced_cfm":balanced.detach()}
        if mmd > 0:
            # Use free samples from the actual sampler path, with gradients.
            generated = self.integrate(
                self.initial_noise(torch.randn_like(target))[:, None], condition, mmd_steps)[:, 0]
            distribution = soft_environment_mmd(target, generated, q, projection)
            loss = loss + mmd * distribution
            info["environment_mmd"] = distribution.detach()
        if distill > 0:
            k = q.shape[1]
            if embedding is None or embedding.weight.shape != (k, self.dim):
                raise ValueError("the optional teacher needs a TRAIN-only environment embedding")
            conditional = condition[:, None] + embedding.weight[None, :, None, None, :]
            conditional = conditional.reshape(b*k, c, self.patches, self.dim)
            teacher = self.velocity(mixed.repeat_interleave(k, 0)[:, None],
                time.repeat_interleave(k, 0)[:, None, None], conditional, self.patch_len).reshape(b, k, c, h)
            supervised = (q * (teacher - desired[:, None]).square().mean((2, 3))).sum(1).mean()
            soft_target = (q[:, :, None, None] * teacher.detach()).sum(1)
            student = (velocity - soft_target).square().mean()
            loss = loss + supervised + distill * student
            info.update(teacher_cfm=supervised.detach(), student_distillation=student.detach())
        return loss, info
