"""Parameter-free complementary modulation of the existing residual Flow.

All point-system inputs are detached and expressed in the caller's data units.
The modulation is a deterministic scale factor, not a variance estimate or a
second predictor. NULL is a zero-correction expert carrying the unused mass.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .probability_heads import FlowResidualHead


MODES = ("baseline", "u_condition", "complementary",
         "complementary_u", "shuffled_modulation")


def _detached(value, reference, name):
    if value is None:
        raise ValueError(name + " is required")
    value = torch.as_tensor(value, device=reference.device,
                            dtype=reference.dtype).detach()
    if not torch.isfinite(value).all():
        raise ValueError(name + " must be finite")
    return value


class ComplementaryResidualFlow(nn.Module):
    """One existing Flow, optionally using an externally supplied U adapter.

    ``q`` is [B,C,K] (or [B,K]) and expert corrections are [B,C,K,T].
    Optional reliability is [K,T] or [B,C,K,T]. The effective weights are
    ``w = q * reliability``; missing mass belongs to a zero-correction NULL.
    ``point_prediction`` must equal ``invariant_prediction + sum(w * delta)``
    for modulation modes, unless ``allow_no_identity`` explicitly opts out.
    No future target is consulted in the modulation calculation.

    For shuffled_modulation, supply a batch permutation ``shuffle_index`` or
    an externally prepared, event-level shuffled scale factor ``shuffled_modulation``
    of shape [B,T,C]. A batch permutation is only an API convenience; the
    experiment runner should shuffle at the independent event level.
    """

    is_affine = False

    def __init__(self, dim, pred_len, patch_len=16, environments=3,
                 mode="complementary", modulation_lambda=0.75,
                 u_condition_adapter=None, flow=None, eps_rel=1e-6,
                 allow_no_identity=False):
        super().__init__()
        if min(dim, pred_len, patch_len, environments) < 1:
            raise ValueError("dimensions must be positive")
        if mode not in MODES:
            raise ValueError("unsupported complementary Flow mode")
        if not math.isfinite(modulation_lambda) or not 0 <= modulation_lambda < 1:
            raise ValueError("modulation_lambda must be in [0,1)")
        if not math.isfinite(eps_rel) or eps_rel <= 0:
            raise ValueError("eps_rel must be positive and finite")
        if mode in ("u_condition", "complementary_u") and u_condition_adapter is None:
            raise ValueError("U modes require an externally supplied condition adapter")
        if u_condition_adapter is not None and not callable(u_condition_adapter):
            raise ValueError("u_condition_adapter must be callable")
        if flow is not None and (not isinstance(flow, FlowResidualHead) or
                                 (flow.dim, flow.pred_len, flow.patch_len) !=
                                 (dim, pred_len, patch_len)):
            raise ValueError("flow must be a matching FlowResidualHead")
        self.dim, self.pred_len, self.patch_len = dim, pred_len, patch_len
        self.environments, self.mode = environments, mode
        self.modulation_lambda = float(modulation_lambda)
        self.eps_rel = float(eps_rel)
        self.allow_no_identity = bool(allow_no_identity)
        self.patches = math.ceil(pred_len / patch_len)
        self.flow = flow if flow is not None else FlowResidualHead(dim, pred_len, patch_len)
        self.u_condition_adapter = u_condition_adapter

    def config(self):
        return dict(dim=self.dim, pred_len=self.pred_len,
                    patch_len=self.patch_len, environments=self.environments,
                    mode=self.mode, modulation_lambda=self.modulation_lambda,
                    eps_rel=self.eps_rel, allow_no_identity=self.allow_no_identity)

    def set_theta_scale(self, scale):
        self.flow.set_theta_scale(scale)

    def _point_scale(self, point_prediction, scale):
        if not torch.is_tensor(point_prediction) or not point_prediction.is_floating_point():
            raise ValueError("point_prediction must be a floating tensor")
        point = point_prediction.detach()
        if (point.ndim != 3 or point.shape[1] != self.pred_len or
                min(point.shape) < 1 or not torch.isfinite(point).all()):
            raise ValueError("point_prediction must be finite [B,T,C]")
        scale = _detached(scale, point, "scale")
        if scale.shape != (point.shape[0], 1, point.shape[2]) or (scale <= 0).any():
            raise ValueError("scale must be positive history-only [B,1,C]")
        return point, scale

    def modulation_details(self, point_prediction, scale, *, q=None,
                           invariant_prediction=None, expert_corrections=None,
                           reliability=None, shuffle_index=None,
                           shuffled_modulation=None):
        """Return detached physical-energy terms and scale factor.

        Shapes: weights [B,C,K,T]; delta, u_full, clarity, modulation [B,T,C].
        The identity ``sum(w*correction**2) = delta**2 + u_full`` includes
        NULL mass. ``modulation`` lies in [sqrt(1-lambda), 1].
        """
        point, scale = self._point_scale(point_prediction, scale)
        b, t, c = point.shape
        if shuffled_modulation is not None:
            if self.mode != "shuffled_modulation" or shuffle_index is not None:
                raise ValueError("shuffled_modulation is exclusive to shuffled mode")
            factor = _detached(shuffled_modulation, point, "shuffled_modulation")
            lower = math.sqrt(1 - self.modulation_lambda)
            if (factor.shape != point.shape or (factor < lower - 1e-6).any() or
                    (factor > 1 + 1e-6).any()):
                raise ValueError("shuffled_modulation must be [B,T,C] within scale bounds")
            factor = factor.clamp(lower, 1)
            return dict(modulation=factor, effective_scale=scale * factor)
        if q is None or invariant_prediction is None or expert_corrections is None:
            raise ValueError("q, invariant_prediction and expert_corrections are required")
        # FP32 avoids underflow of the relative epsilon under mixed precision.
        working = torch.float32 if point.dtype in (torch.float16, torch.bfloat16) else point.dtype
        point_w, scale_w = point.to(working), scale.to(working)
        q = _detached(q, point_w, "q")
        k = self.environments
        if q.shape == (b, k):
            q = q[:, None, :].expand(b, c, k)
        if (q.shape != (b, c, k) or (q < 0).any() or
                (q.sum(-1) > 1 + 1e-5).any()):
            raise ValueError("q must be nonnegative [B,C,K] or [B,K], sum <= 1")
        q = q / q.sum(-1, keepdim=True).clamp_min(1)
        invariant = _detached(invariant_prediction, point_w, "invariant_prediction")
        if invariant.shape != point.shape:
            raise ValueError("invariant_prediction must be [B,T,C]")
        expert = _detached(expert_corrections, point_w, "expert_corrections")
        if expert.shape != (b, c, k, t):
            raise ValueError("expert_corrections must be [B,C,K,T]")
        if reliability is None:
            rel = torch.ones_like(expert)
        else:
            rel = _detached(reliability, point_w, "reliability")
            if rel.shape == (k, t):
                rel = rel[None, None].expand_as(expert)
            if rel.shape != expert.shape or (rel < 0).any() or (rel > 1).any():
                raise ValueError("reliability must be [K,T] or [B,C,K,T] in [0,1]")
        weights = q[..., None] * rel
        null_mass = (1 - weights.sum(2)).clamp_min(0)
        delta = (weights * expert).sum(2)
        u_full = ((weights * (expert - delta[:, :, None]).square()).sum(2)
                  + null_mass * delta.square())
        energy = (weights * expert.square()).sum(2)
        delta_t = delta.transpose(1, 2)
        u_t = u_full.transpose(1, 2)
        energy_t = energy.transpose(1, 2)
        identity_gap = point_w - invariant - delta_t
        if not self.allow_no_identity and self.mode in (
                "complementary", "complementary_u", "shuffled_modulation"):
            tolerance = 1e-5 + 1e-4 * torch.maximum(
                torch.maximum(point_w.abs(), invariant.abs()), scale_w)
            if (identity_gap.abs() > tolerance).any():
                raise ValueError("point_prediction must equal invariant + weighted corrections")
        clarity = delta_t.square() / (
            delta_t.square() + u_t + self.eps_rel * scale_w.square())
        clarity = clarity.clamp(0, 1)
        factor = (1 - self.modulation_lambda * clarity).sqrt()
        if shuffle_index is not None:
            if self.mode != "shuffled_modulation":
                raise ValueError("shuffle_index is exclusive to shuffled mode")
            index = torch.as_tensor(shuffle_index, device=point.device)
            if (index.shape != (b,) or index.dtype not in
                    (torch.int32, torch.int64) or
                    not torch.equal(torch.sort(index.long()).values,
                                    torch.arange(b, device=point.device))):
                raise ValueError("shuffle_index must be a permutation of the batch")
            factor = factor.index_select(0, index.long())
        elif self.mode == "shuffled_modulation":
            raise ValueError("shuffled mode requires shuffle_index or shuffled_modulation")
        factor = factor.to(scale.dtype)
        return dict(weights=weights.detach(), null_mass=null_mass.transpose(1, 2).detach(),
                    delta=delta_t.detach(), u_full=u_t.detach(),
                    disagreement=u_full.detach(),
                    normalized_disagreement=(u_full / scale_w.transpose(1, 2).square()).detach(),
                    total_energy=energy_t.detach(), clarity=clarity.detach(),
                    modulation=factor.detach(), effective_scale=(scale * factor).detach(),
                    identity_gap=identity_gap.detach())

    def condition(self, condition, point_prediction, scale, *,
                  condition_encoder=None, u_features=None):
        point, scale = self._point_scale(point_prediction, scale)
        signal = _detached(condition, point, "condition")
        if condition_encoder is not None:
            signal = condition_encoder(signal, point, scale)
        if (signal.shape != (point.shape[0], point.shape[2], self.patches, self.dim)
                or not torch.isfinite(signal).all()):
            raise ValueError("condition must be finite [B,C,ceil(T/patch_len),dim]")
        if self.mode not in ("u_condition", "complementary_u"):
            return signal
        features = _detached(u_features, point, "u_features")
        if features.shape == (point.shape[0], point.shape[2], self.pred_len):
            features = features[..., None]
        if (features.ndim != 4 or features.shape[:3] !=
                (point.shape[0], point.shape[2], self.pred_len)):
            raise ValueError("u_features must be [B,C,T,F] or [B,C,T]")
        result = self.u_condition_adapter(signal, features)
        if result.shape != signal.shape or not torch.isfinite(result).all():
            raise ValueError("U adapter must return finite condition of same shape")
        return result

    def _prepared(self, condition, point_prediction, scale, *,
                  condition_encoder=None, u_features=None, q=None,
                  invariant_prediction=None, expert_corrections=None,
                  reliability=None, shuffle_index=None,
                  shuffled_modulation=None):
        point, scale = self._point_scale(point_prediction, scale)
        signal = self.condition(condition, point, scale,
                                condition_encoder=condition_encoder,
                                u_features=u_features)
        details = None
        if self.mode in ("complementary", "complementary_u", "shuffled_modulation"):
            details = self.modulation_details(
                point, scale, q=q, invariant_prediction=invariant_prediction,
                expert_corrections=expert_corrections, reliability=reliability,
                shuffle_index=shuffle_index, shuffled_modulation=shuffled_modulation)
            scale = details["effective_scale"]
        return signal, point, scale, details

    def training_loss(self, condition, point_prediction, y_true, scale, *,
                      condition_encoder=None, u_features=None, q=None,
                      invariant_prediction=None, expert_corrections=None,
                      reliability=None, shuffle_index=None,
                      shuffled_modulation=None):
        signal, point, effective_scale, details = self._prepared(
            condition, point_prediction, scale, condition_encoder=condition_encoder,
            u_features=u_features, q=q, invariant_prediction=invariant_prediction,
            expert_corrections=expert_corrections, reliability=reliability,
            shuffle_index=shuffle_index, shuffled_modulation=shuffled_modulation)
        truth = _detached(y_true, point, "y_true")
        if truth.shape != point.shape:
            raise ValueError("y_true must match point_prediction")
        loss, diagnostics = self.flow.training_loss(signal, point, truth, effective_scale)
        diagnostics = dict(diagnostics)
        diagnostics["point_MSE_data_space"] = (point - truth).square().mean().detach()
        diagnostics["point_MAE_data_space"] = (point - truth).abs().mean().detach()
        if details is not None:
            for key in ("clarity", "modulation", "u_full", "total_energy"):
                if key in details:
                    diagnostics[key + "_mean"] = details[key].mean().detach()
            if "identity_gap" in details:
                diagnostics["identity_gap_max"] = details["identity_gap"].abs().max().detach()
        return loss, diagnostics

    @torch.no_grad()
    def sample(self, condition, point_prediction, scale, num_samples, generator,
               chunk_size=10, steps=12, *, condition_encoder=None,
               u_features=None, q=None, invariant_prediction=None,
               expert_corrections=None, reliability=None, shuffle_index=None,
               shuffled_modulation=None):
        if min(num_samples, chunk_size, steps) < 1:
            raise ValueError("num_samples, chunk_size, steps must be positive")
        signal, point, effective_scale, details = self._prepared(
            condition, point_prediction, scale, condition_encoder=condition_encoder,
            u_features=u_features, q=q, invariant_prediction=invariant_prediction,
            expert_corrections=expert_corrections, reliability=reliability,
            shuffle_index=shuffle_index, shuffled_modulation=shuffled_modulation)
        result = self.flow.sample(signal, point, effective_scale, num_samples,
                                  generator, chunk_size, steps)
        samples = result["y_samples"]
        result.update(point_prediction=point, y_inv=point, y_mean=samples.mean(1),
                      y_median=samples.median(1).values,
                      lower_95=torch.quantile(samples, .025, dim=1),
                      upper_95=torch.quantile(samples, .975, dim=1))
        if details is not None:
            result["modulation"] = details["modulation"]
        return result
