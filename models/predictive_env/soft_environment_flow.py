"""Optional soft-environment conditioning of the existing residual Flow.

The point system is a read-only source of context. No future label enters the
condition or the sampling API. This module does not estimate a new point
forecast or treat expert disagreement as a prescribed predictive variance.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .probability_heads import FlowResidualHead
from .residual_difference.condition import ResidualDifferenceCondition


MODES = ("baseline", "environment", "variation", "full")


def _detached(value, reference, name):
    value = torch.as_tensor(value, device=reference.device,
                            dtype=reference.dtype).detach()
    if not torch.isfinite(value).all():
        raise ValueError(name + " must be finite")
    return value


class SoftEnvironmentResidualFlow(nn.Module):
    """One shared Flow, with a small zero-initialized condition adapter.

    Prediction/target units are the caller's data units, normally the TSL
    TRAIN-standardized space. Only the internal residual target and context
    are divided by a strictly positive history-only scale; decoding restores
    these units before any metric is evaluated.

    q is history-router output [B,C,K] (or [B,K]), with sum <= 1. The missing
    mass denotes NULL. Expert corrections are [B,C,K,T], in prediction units,
    *not* full candidate forecasts. If support is supplied it must contain
    prefix-only independent event counts, not counts of overlapping windows.
    Missing support/reliability means no such filtering; it is not evidence
    that the experts were empirically validated.
    """
    is_affine = False

    def __init__(self, dim, pred_len, patch_len=16, environments=3,
                 mode="full", support_prior=5.0):
        super().__init__()
        if min(dim, pred_len, patch_len, environments) < 1:
            raise ValueError("dimensions must be positive")
        if mode not in MODES:
            raise ValueError("unsupported soft-environment Flow mode")
        if not math.isfinite(support_prior) or support_prior <= 0:
            raise ValueError("support_prior must be positive and finite")
        self.dim, self.pred_len, self.patch_len = dim, pred_len, patch_len
        self.environments, self.mode = environments, mode
        self.support_prior = float(support_prior)
        self.patches = math.ceil(pred_len / patch_len)
        self.flow = FlowResidualHead(dim, pred_len, patch_len)
        self.condition_adapter = ResidualDifferenceCondition(
            environments + 8, dim, patch_len)

    def config(self):
        return dict(dim=self.dim, pred_len=self.pred_len,
                    patch_len=self.patch_len, environments=self.environments,
                    mode=self.mode, support_prior=self.support_prior)

    def set_theta_scale(self, scale):
        self.flow.set_theta_scale(scale)

    def _point_scale(self, point, scale):
        if not torch.is_tensor(point) or not point.is_floating_point():
            raise ValueError("point_prediction must be a floating tensor")
        point = point.detach()
        if point.ndim != 3 or point.shape[1] != self.pred_len:
            raise ValueError("point_prediction must be [B,T,C]")
        if min(point.shape) < 1 or not torch.isfinite(point).all():
            raise ValueError("point_prediction must be nonempty and finite")
        scale = _detached(scale, point, "scale")
        if scale.shape != (point.shape[0], 1, point.shape[2]):
            raise ValueError("scale must be [B,1,C], computed from history")
        if (scale <= 0).any():
            raise ValueError("scale must be strictly positive")
        return point, scale

    def build_features(self, point_prediction, scale, *, q,
                       invariant_prediction, expert_corrections,
                       reliability=None, support=None):
        """Return [B,C,T,K+8] causal, detached condition features.

        Columns: K router masses, conditional route entropy, NULL mass,
        supported mass, reliable mass, signed/absolute point-minus-invariant,
        reliable expert mean correction, reliable expert disagreement.
        """
        point, scale = self._point_scale(point_prediction, scale)
        # Context is detached, so inexpensive FP32 statistics are safe under
        # AMP and avoid 0/0 for NULL routes when 1e-12 underflows in float16.
        if point.dtype in (torch.float16, torch.bfloat16):
            point, scale = point.float(), scale.float()
        b, t, c = point.shape
        k = self.environments
        q = _detached(q, point, "q")
        if q.shape == (b, k):
            q = q[:, None, :].expand(b, c, k)
        if q.shape != (b, c, k):
            raise ValueError("q must be [B,C,K] or [B,K]")
        if (q < 0).any() or (q > 1).any() or (q.sum(-1) > 1 + 1e-5).any():
            raise ValueError("q must be nonnegative probabilities with sum <= 1")
        # Correct only floating point overshoot, never silently softmax logits.
        q = q / q.sum(-1, keepdim=True).clamp_min(1)
        inv = _detached(invariant_prediction, point, "invariant_prediction")
        if inv.shape != point.shape:
            raise ValueError("invariant_prediction must match point_prediction")
        expert = _detached(expert_corrections, point, "expert_corrections")
        if expert.shape != (b, c, k, t):
            raise ValueError("expert_corrections must be [B,C,K,T]")
        if support is None:
            supported = torch.ones_like(q)
        else:
            support = _detached(support, point, "support")
            if support.shape == (k,):
                support = support[None, None, :].expand(b, c, k)
            if support.shape != q.shape or (support < 0).any():
                raise ValueError("support must be nonnegative [K] or [B,C,K]")
            supported = support / (support + self.support_prior)
        if reliability is None:
            rel = torch.ones_like(expert)
        else:
            rel = _detached(reliability, point, "reliability")
            if rel.shape == (k, t):
                rel = rel[None, None].expand_as(expert)
            if rel.shape != expert.shape or (rel < 0).any() or (rel > 1).any():
                raise ValueError("reliability must be [K,T] or [B,C,K,T] in [0,1]")
        mass = q.sum(-1)
        conditional_q = q / mass[..., None].clamp_min(1e-12)
        entropy = -(conditional_q * conditional_q.clamp_min(1e-12).log()).sum(-1)
        entropy = entropy / math.log(k) if k > 1 else torch.zeros_like(entropy)
        supported_mass = (q * supported).sum(-1)
        weights = (q * supported)[..., None] * rel
        reliable_mass = weights.sum(2)
        expert_normalized = expert / scale.transpose(1, 2)[..., None]
        weighted_mean = (weights * expert_normalized).sum(2)
        center = weighted_mean / reliable_mass.clamp_min(1e-12)
        disagreement = (weights * (expert_normalized - center[:, :, None])
                        .square()).sum(2).clamp_min(0).sqrt()
        difference = ((point - inv) / scale).transpose(1, 2)
        static = torch.cat((q, entropy[..., None], (1-mass)[..., None],
                            supported_mass[..., None]), -1)
        static = static[:, :, None].expand(b, c, t, k + 3)
        result = torch.cat((static, torch.stack((reliable_mass, difference,
                            difference.abs(), weighted_mean, disagreement), -1)), -1)
        if self.mode == "baseline":
            result = torch.zeros_like(result)
        elif self.mode == "environment":
            result = torch.cat((result[..., :k+4],
                                torch.zeros_like(result[..., k+4:])), -1)
        elif self.mode == "variation":
            result = torch.cat((torch.zeros_like(result[..., :k+4]),
                                result[..., k+4:]), -1)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite normalized context; inspect history scale")
        return result.detach()

    def condition(self, condition, point_prediction, scale,
                  condition_encoder=None, **context):
        point, scale = self._point_scale(point_prediction, scale)
        condition = _detached(condition, point, "condition")
        # When used through ProbabilityHeadBank, `condition` is the frozen
        # future feature, not an already encoded graph. Train the Flow-owned
        # encoder without ever backpropagating into the point system.
        if condition_encoder is not None:
            condition = condition_encoder(condition, point, scale)
        if condition.shape != (point.shape[0], point.shape[2], self.patches, self.dim):
            raise ValueError("condition must be [B,C,ceil(T/patch_len),dim]")
        features = self.build_features(point, scale, **context)
        if self.mode == "baseline":
            return condition
        return self.condition_adapter(condition, features)

    def training_loss(self, condition, point_prediction, y_true, scale,
                      condition_encoder=None, **context):
        point, scale = self._point_scale(point_prediction, scale)
        truth = _detached(y_true, point, "y_true")
        if truth.shape != point.shape:
            raise ValueError("y_true must match point_prediction")
        signal = self.condition(condition, point, scale,
                                condition_encoder=condition_encoder, **context)
        loss, diagnostics = self.flow.training_loss(signal, point, truth, scale)
        diagnostics = dict(diagnostics)
        diagnostics["point_MSE_data_space"] = (point-truth).square().mean().detach()
        diagnostics["point_MAE_data_space"] = (point-truth).abs().mean().detach()
        return loss, diagnostics

    @torch.no_grad()
    def sample(self, condition, point_prediction, scale, num_samples, generator,
               chunk_size=10, steps=12, condition_encoder=None, **context):
        if min(num_samples, chunk_size, steps) < 1:
            raise ValueError("num_samples, chunk_size, steps must be positive")
        point, scale = self._point_scale(point_prediction, scale)
        signal = self.condition(condition, point, scale,
                                condition_encoder=condition_encoder, **context)
        result = self.flow.sample(signal, point, scale, num_samples, generator,
                                  chunk_size, steps)
        samples = result["y_samples"]
        result.update(point_prediction=point, y_inv=point, y_mean=samples.mean(1),
                      y_median=samples.median(1).values,
                      lower_95=torch.quantile(samples, .025, dim=1),
                      upper_95=torch.quantile(samples, .975, dim=1))
        return result
