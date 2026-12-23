"""A shared, joint residual Flow with stratified environment mixture draws.

The frozen point system supplies ``condition`` (history-only patch features),
``point_prediction``, ``history_scale`` and sample-level router probabilities.
Every one of these inputs is detached.  The Flow models the *full* residual
trajectory [T,C]. Inference generates M common-noise paths for *every* one of
the K environments and attaches weight q[e]/M to each complete trajectory;
there is no categorical resampling. One Flow and one low-rank mixer are shared by all K
environments; the only environment-specific parameters are K embeddings.

The original FlowResidualHead's temporal network flattens channels into the
batch dimension.  Its output therefore has conditionally independent channel
dynamics.  The shared low-rank velocity mixer below supplies the missing joint
cross-channel dependence without K copies of the probability network.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .probability_heads import FlowResidualHead
from utils.fpem_weighted_probabilistic import weighted_mean, weighted_quantile


def decompose_mixture_moments(q, conditional_mean, conditional_variance):
    """Law of total variance for [B,K,T,C] conditional moments.

    Returns elementwise tensors [B,T,C].  ``within`` measures stochastic
    variation given an environment; ``between`` measures the spread of the
    environment-conditional means.  Monte Carlo estimates of the conditional
    moments can be passed directly, with ``unbiased=False`` variance.
    """
    if q.ndim != 2 or conditional_mean.ndim != 4:
        raise ValueError("q [B,K] and conditional moments [B,K,T,C] required")
    if (conditional_mean.shape != conditional_variance.shape or
            conditional_mean.shape[:2] != q.shape):
        raise ValueError("conditional moment and q shapes disagree")
    if (not torch.isfinite(q).all() or not torch.isfinite(conditional_mean).all()
            or not torch.isfinite(conditional_variance).all()):
        raise ValueError("mixture moments must be finite")
    if (q < 0).any() or (conditional_variance < 0).any():
        raise ValueError("q and conditional variances must be nonnegative")
    if not torch.allclose(q.sum(-1), torch.ones_like(q[:, 0]),
                          rtol=1e-4, atol=1e-5):
        raise ValueError("sample-level q must sum to one")
    q = q / q.sum(-1, keepdim=True)
    weight = q[:, :, None, None]
    mean = (weight * conditional_mean).sum(1)
    within = (weight * conditional_variance).sum(1)
    between = (weight * (conditional_mean - mean[:, None]).square()).sum(1)
    total = within + between
    return {"predictive_mean": mean, "within_variance": within,
            "between_variance": between, "total_variance": total}


class EnvironmentMixtureResidualFlow(nn.Module):
    """One Flow with K embeddings and a sample-level categorical environment.

    Args:
        dim: Width of each frozen condition patch.
        pred_len: Forecast horizon T.
        channels: Joint residual channel count C.
        patch_len: Condition patch length.
        environments: Number of environments K.
        channel_rank: Rank of the shared cross-channel velocity adapter.

    ``condition`` is [B,C,ceil(T/patch_len),dim], ``point_prediction`` and
    ``y_true`` are [B,T,C], ``history_scale`` is positive [B,1,C], and ``q``
    is a sample-level categorical distribution [B,K]. All numerical outputs
    remain in the point system's input units (normally TRAIN-standardized).
    """

    def __init__(self, dim, pred_len, channels, patch_len=16,
                 environments=3, channel_rank=8):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in
               (dim, pred_len, channels, patch_len, environments, channel_rank)):
            raise ValueError("dimensions and channel_rank must be positive integers")
        self.dim, self.pred_len, self.channels = dim, pred_len, channels
        self.patch_len, self.environments = patch_len, environments
        self.patches = math.ceil(pred_len / patch_len)
        self.channel_rank = min(channel_rank, channels)
        self.flow = FlowResidualHead(dim, pred_len, patch_len)
        self.environment_embedding = nn.Embedding(environments, dim)
        nn.init.normal_(self.environment_embedding.weight, std=0.02)
        # The second projection starts at zero, preserving the old Flow's
        # initial velocity while allowing learned cross-channel coupling.
        self.channel_mixer = nn.Sequential(
            nn.Linear(channels, self.channel_rank, bias=False),
            nn.Linear(self.channel_rank, channels, bias=False),
        )
        nn.init.orthogonal_(self.channel_mixer[0].weight)
        nn.init.zeros_(self.channel_mixer[1].weight)

    def config(self):
        return dict(dim=self.dim, pred_len=self.pred_len,
                    channels=self.channels, patch_len=self.patch_len,
                    environments=self.environments,
                    channel_rank=self.channel_rank)

    def _inputs(self, condition, point_prediction, history_scale, q, y_true=None):
        reference = self.environment_embedding.weight

        def frozen(value, name):
            value = torch.as_tensor(value, device=reference.device,
                                    dtype=reference.dtype).detach()
            if not torch.isfinite(value).all():
                raise ValueError(name + " must be finite")
            return value

        point = frozen(point_prediction, "point_prediction")
        if (point.ndim != 3 or point.shape[1:] != (self.pred_len, self.channels)
                or point.shape[0] < 1):
            raise ValueError("point_prediction must be nonempty [B,T,C]")
        b = point.shape[0]
        condition = frozen(condition, "condition")
        if condition.shape != (b, self.channels, self.patches, self.dim):
            raise ValueError("condition must be history-only [B,C,P,D]")
        scale = frozen(history_scale, "history_scale")
        if scale.shape != (b, 1, self.channels) or (scale <= 0).any():
            raise ValueError("history_scale must be strictly positive [B,1,C]")
        q = frozen(q, "q")
        if q.shape != (b, self.environments) or (q < 0).any() or (q > 1).any():
            raise ValueError("q must be sample-level probabilities [B,K]")
        if not torch.allclose(q.sum(-1), torch.ones(b, device=q.device,
                                                    dtype=q.dtype),
                              rtol=1e-4, atol=1e-5):
            raise ValueError("sample-level q must sum to one")
        q = q / q.sum(-1, keepdim=True)
        truth = None
        if y_true is not None:
            truth = frozen(y_true, "y_true")
            if truth.shape != point.shape:
                raise ValueError("y_true must match point_prediction")
        return condition, point, scale, q, truth

    def _condition_for_indices(self, condition, environment_indices):
        """Attach exactly one embedding to every channel of each trajectory."""
        b, s = environment_indices.shape
        if condition.shape[0] != b:
            raise ValueError("environment indices and condition batch disagree")
        embedding = self.environment_embedding(environment_indices)
        return (condition[:, None] + embedding[:, :, None, None, :]).reshape(
            b * s, self.channels, self.patches, self.dim)

    def _velocity(self, residual, time, condition):
        """Shared velocity with a trainable joint, cross-channel correction."""
        base = self.flow.velocity(residual, time, condition, self.patch_len)
        mixed = self.channel_mixer(base.transpose(-1, -2)).transpose(-1, -2)
        return base + mixed

    def training_loss(self, condition, point_prediction, y_true,
                      history_scale, q, *, train_env_mass, train_size):
        """Unbiased mini-batch estimator of the balanced full-TRAIN objective.

        ``train_env_mass[e] = sum_{i in TRAIN} q[i,e]`` and ``train_size=N``
        must come from the entire TRAIN split, not the current mini-batch.
        Uniformly sampled mini-batches estimate

            (1/K) sum_e (1/(N_e+eps)) sum_i q[i,e] E_{z,tau} ||v_e-u||^2.

        In each batch this is ``mean_i sum_e q[i,e]*N/(K*(N_e+eps))*loss[i,e]``.
        For nonuniform row sampling, use a uniform TRAIN sampler or apply the
        appropriate inverse inclusion probabilities outside this method.
        """
        condition, point, scale, q, truth = self._inputs(
            condition, point_prediction, history_scale, q, y_true)
        if type(train_size) is not int or train_size < point.shape[0]:
            raise ValueError("train_size must be the full TRAIN row count")
        mass = torch.as_tensor(train_env_mass, device=point.device,
                               dtype=point.dtype).detach()
        if mass.shape != (self.environments,) or not torch.isfinite(mass).all():
            raise ValueError("train_env_mass must be finite full-TRAIN [K]")
        if (mass < 0).any() or not torch.allclose(
                mass.sum(), mass.new_tensor(train_size), rtol=1e-4, atol=1e-3):
            raise ValueError("full-TRAIN environment masses must be nonnegative and sum to N")
        if ((mass == 0) & (q.sum(0) > 0)).any():
            raise ValueError("batch q has positive mass in an environment absent from full TRAIN")
        b, k = q.shape
        target = self.flow.residual_target(point, truth, scale).detach()
        initial = torch.randn_like(target)
        tau = torch.rand((b, 1, 1), device=point.device, dtype=point.dtype)
        mixed = (1 - tau) * initial + tau * target
        all_indices = torch.arange(k, device=point.device)[None].expand(b, k)
        env_condition = self._condition_for_indices(condition, all_indices)
        env_residual = mixed[:, None].expand(b, k, self.channels,
                                             self.pred_len).reshape(
                                                 b * k, 1, self.channels,
                                                 self.pred_len)
        env_tau = tau.repeat_interleave(k, dim=0)[:, None, None]
        velocity = self._velocity(env_residual, env_tau, env_condition).reshape(
            b, k, self.channels, self.pred_len)
        per_sample_env = (velocity - (target - initial)[:, None]).square().mean(
            dim=(-1, -2))
        # No threshold/argmax: preserve every positive probability, including
        # very small ones. An exactly zero full-TRAIN mass has zero contribution.
        full_train_weights = ((q / (mass[None] + 1e-8)) * (train_size / k)).detach()
        loss = (per_sample_env * full_train_weights).sum(-1).mean()
        diagnostics = {
            "environment_flow_matching": loss.detach(),
            "per_environment_batch_mse": (
                (q * per_sample_env).sum(0) / q.sum(0).clamp_min(1e-12)).detach(),
            "batch_environment_mass": q.sum(0).detach(),
            "train_environment_mass": mass,
            "zero_support_environments": mass == 0,
            "point_MSE_data_space": (point - truth).square().mean().detach(),
        }
        return loss, diagnostics

    def _integrate(self, condition, residual, environment_indices, steps):
        b, s = environment_indices.shape
        env_condition = self._condition_for_indices(condition, environment_indices)
        residual = residual.reshape(b * s, 1, self.channels, self.pred_len)
        for step in range(steps):
            residual = residual + self._velocity(
                residual, (step + 0.5) / steps, env_condition) / steps
        return residual.reshape(b, s, self.channels, self.pred_len)

    @torch.no_grad()
    def sample(self, condition, point_prediction, history_scale, q,
               num_samples, generator, *, chunk_size=10, steps=12):
        """Generate M paths for each e, then weight every path by q[e]/M.

        ``num_samples`` means M *per environment* and total S=K*M.  Each
        environment receives the same Gaussian initial paths, so estimated
        between-environment mean variance is not inflated by independent
        Monte Carlo noise.  Paths remain full [T,C] trajectories.
        """
        if any(type(value) is not int or value < 1 for value in
               (num_samples, chunk_size, steps)):
            raise ValueError("num_samples, chunk_size, steps must be positive")
        condition, point, scale, q, _ = self._inputs(
            condition, point_prediction, history_scale, q)
        b, k = q.shape
        residual_by_environment = torch.empty(
            (b, k, num_samples, self.channels, self.pred_len),
            device=point.device, dtype=point.dtype)
        for start in range(0, num_samples, chunk_size):
            count = min(chunk_size, num_samples - start)
            initial = torch.randn((b, count, self.channels, self.pred_len),
                                  device=point.device, dtype=point.dtype,
                                  generator=generator)
            for e in range(k):
                indices = torch.full((b, count), e, device=point.device,
                                     dtype=torch.long)
                residual_by_environment[:, e, start:start + count] = (
                    self._integrate(condition, initial, indices, steps))
        residual = residual_by_environment.reshape(
            b, k * num_samples, self.channels, self.pred_len)
        indices = torch.arange(k, device=point.device).repeat_interleave(
            num_samples)[None].expand(b, -1)
        weights = q.repeat_interleave(num_samples, dim=1) / num_samples
        samples = self.flow.decode_residual(residual, point, scale)
        # In the runner's identity-scale protocol this is a view; only other
        # scales need a separate tensor to expose residuals in decoded units.
        residual_full = residual.permute(0, 1, 3, 2)
        if not bool(torch.all(scale == 1)):
            residual_full = residual_full * scale[:, None]
        moments = self._moments_from_stratified_samples(
            residual_full, point, q, num_samples)
        lower, median, upper = weighted_quantile(
            samples, weights, [0.025, 0.5, 0.975])
        return {
            "y_samples": samples,
            "sample_weights": weights,
            "residual_samples": residual,
            "residual_samples_full": residual_full,
            "environment_indices": indices,
            "gamma_samples": None,
            "beta_samples": None,
            "point_prediction": point,
            "y_inv": point,
            "q": q,
            "samples_per_environment": num_samples,
            "y_mean": weighted_mean(samples, weights),
            "y_median": median,
            "lower_95": lower,
            "upper_95": upper,
            **moments,
        }

    @staticmethod
    def _moments_from_stratified_samples(samples, point, q,
                                         samples_per_environment):
        """Exact moments from the decoded residuals, not large-offset forecasts."""
        b, s, t, c = samples.shape
        k = q.shape[1]
        if s != k * samples_per_environment:
            raise ValueError("stratified sample count does not match K*M")
        by_environment = samples.reshape(b, k, samples_per_environment, t, c)
        conditional_residual_mean = by_environment.mean(2)
        conditional_variance = by_environment.var(2, unbiased=False)
        decomposition = decompose_mixture_moments(
            q, conditional_residual_mean, conditional_variance)
        entropy = -(q * q.clamp_min(1e-12).log()).sum(-1)
        entropy = (entropy / math.log(k) if k > 1 else torch.zeros_like(entropy)).clamp(0,1)
        within = decomposition["within_variance"]
        between = decomposition["between_variance"]
        total = decomposition["total_variance"]
        return {
            "conditional_mean": conditional_residual_mean + point[:, None],
            "conditional_residual_mean": conditional_residual_mean,
            "conditional_variance": conditional_variance,
            "predictive_mean": decomposition["predictive_mean"] + point,
            "within_variance": within,
            "between_variance": between,
            "total_variance": total,
            "environment_entropy": entropy,
            "per_environment_residual_uncertainty": conditional_variance.mean((2, 3)),
            "residual_uncertainty": within.mean((1, 2)),
            "between_uncertainty": between.mean((1, 2)),
            "total_uncertainty": total.mean((1, 2)),
        }

    @torch.no_grad()
    def variance_decomposition(self, condition, point_prediction,
                               history_scale, q, num_samples_per_environment,
                               generator, *, chunk_size=10, steps=12):
        """Backward-compatible helper; reuse ``sample``'s single MC pass."""
        if type(num_samples_per_environment) is not int or num_samples_per_environment < 2:
            raise ValueError("at least two conditional samples are required")
        if any(type(value) is not int or value < 1 for value in (chunk_size, steps)):
            raise ValueError("chunk_size and steps must be positive integers")
        sampled = self.sample(condition, point_prediction, history_scale, q,
                              num_samples_per_environment, generator,
                              chunk_size=chunk_size, steps=steps)
        keys = ("conditional_mean", "conditional_residual_mean",
                "conditional_variance", "predictive_mean",
                "within_variance", "between_variance", "total_variance", "q",
                "environment_entropy", "per_environment_residual_uncertainty",
                "residual_uncertainty", "between_uncertainty", "total_uncertainty")
        result = {key: sampled[key] for key in keys}
        result.update(within_mean=result["within_variance"].mean(),
                      between_mean=result["between_variance"].mean())
        return result


def evaluate_sampled_forecast(sample_result, truth, dataset=None, *,
                              inverse=False, features="M"):
    """Score stratified draws with their weights in the TSLib metric space.

    Inverse transformation and channel selection happen *before* weighted
    mean, CRPS, and interval calculations. ``dataset`` may be omitted for
    input-unit scores. The PI remains uncalibrated.
    """
    from types import SimpleNamespace
    from utils.fpem_evaluation import evaluate_forecasts, prepare_forecast_batch
    from utils.fpem_weighted_probabilistic import weighted_probabilistic_metrics

    if inverse and dataset is None:
        raise ValueError("inverse evaluation requires a dataset")
    samples = sample_result["y_samples"].detach().cpu().numpy().transpose(1, 0, 2, 3)
    point = sample_result["point_prediction"].detach().cpu().numpy()
    truth = torch.as_tensor(truth).detach().cpu().numpy()
    point, true, draws = prepare_forecast_batch(
        point, truth, dataset if dataset is not None else SimpleNamespace(scale=False),
        pred_len=point.shape[1], features=features, inverse=inverse,
        samples=samples)
    draws_tensor = torch.from_numpy(np.ascontiguousarray(draws.transpose(1, 0, 2, 3)))
    true_tensor = torch.from_numpy(np.ascontiguousarray(true))
    point_tensor = torch.from_numpy(np.ascontiguousarray(point))
    weights = sample_result["sample_weights"].detach().cpu().to(draws_tensor.dtype)
    mean = weighted_mean(draws_tensor, weights)
    weighted = weighted_probabilistic_metrics(
        draws_tensor, true_tensor, point_tensor, weights)
    result = evaluate_forecasts(mean.numpy(), true)
    result["crps"] = float(weighted["CRPS"])
    result["picp_95"] = float(weighted["PICP_95"])
    result["mpiw_95"] = float(weighted["MPIW_95"])
    result["energy_score"] = float(weighted["EnergyScore"])
    return result
