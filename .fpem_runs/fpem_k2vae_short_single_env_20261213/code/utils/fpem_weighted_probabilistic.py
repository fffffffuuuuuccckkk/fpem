"""Exact metrics for a finite, weighted empirical forecast distribution.

Samples have shape [B,S,T,C], targets/point forecasts [B,T,C], and weights
[B,S]. Weights are probabilities of whole multivariate trajectories: the same
weight applies to every horizon and channel of one sample. Individual zero
weights are valid; each row must contain positive mass and sum to one.

Quantiles use the left inverse of the weighted empirical CDF. Empirical CRPS
uses an O(S log S) sort and prefix sums, with all weighted pairs included.
Energy Score uses all trajectory pairs but chunks their B x S x S distance
matrix, avoiding a full quadratic allocation or an approximate pair sample.
"""
from __future__ import annotations

import torch


def _samples_weights(samples, weights):
    if not isinstance(samples, torch.Tensor) or samples.ndim != 4:
        raise ValueError("samples must be a torch tensor [B,S,T,C]")
    if not samples.is_floating_point() or min(samples.shape) < 1:
        raise ValueError("samples must be nonempty floating-point [B,S,T,C]")
    if not isinstance(weights, torch.Tensor) or weights.shape != samples.shape[:2]:
        raise ValueError("weights must be a torch tensor [B,S]")
    if weights.device != samples.device:
        raise ValueError("samples and weights must be on the same device")
    if not weights.is_floating_point():
        raise ValueError("weights must be floating-point probabilities")
    if not torch.isfinite(samples).all() or not torch.isfinite(weights).all():
        raise ValueError("samples and weights must be finite")
    if (weights < 0).any():
        raise ValueError("weights must be nonnegative")
    mass = weights.sum(1, keepdim=True)
    if (mass <= 0).any() or not torch.allclose(
            mass, torch.ones_like(mass), rtol=1e-5, atol=1e-6):
        raise ValueError("each weight row must have positive mass summing to one")
    # Remove tiny rounding drift, never substitute equal or uniform weights.
    return weights.to(dtype=samples.dtype) / mass.to(dtype=samples.dtype)


def _target(samples, target, name):
    if not isinstance(target, torch.Tensor) or target.shape != (
            samples.shape[0], samples.shape[2], samples.shape[3]):
        raise ValueError(name + " must be a torch tensor [B,T,C]")
    if target.device != samples.device or not target.is_floating_point():
        raise ValueError(name + " must share the samples device and float type")
    if not torch.isfinite(target).all():
        raise ValueError(name + " must be finite")
    return target.to(dtype=samples.dtype)


def _sorted_distribution(samples, weights):
    values, order = samples.sort(dim=1)
    sorted_weights = torch.gather(
        weights[:, :, None, None].expand_as(samples), 1, order)
    return values, sorted_weights


def _quantiles_from_sorted(values, sorted_weights, quantiles):
    """Return [Q,B,T,C] left-inverse weighted empirical quantiles."""
    if not isinstance(quantiles, torch.Tensor) or quantiles.ndim != 1:
        raise ValueError("quantiles must be a one-dimensional tensor")
    if (not torch.isfinite(quantiles).all() or (quantiles < 0).any()
            or (quantiles > 1).any() or len(quantiles) == 0):
        raise ValueError("quantiles must lie in [0,1]")
    sorted_last = values.permute(0, 2, 3, 1).contiguous()
    cdf = sorted_weights.permute(0, 2, 3, 1).contiguous().cumsum(-1)
    q = quantiles.to(device=values.device, dtype=values.dtype)
    # Scaling by the computed final mass makes q=1 robust to sum rounding.
    threshold = cdf[..., -1:] * q.view(1, 1, 1, -1)
    threshold = threshold.clamp_min(torch.finfo(values.dtype).tiny)
    indices = torch.searchsorted(cdf, threshold.contiguous(), right=False)
    chosen = torch.gather(sorted_last, -1, indices.clamp_max(values.shape[1]-1))
    return chosen.permute(3, 0, 1, 2).contiguous()


def weighted_mean(samples, weights):
    """Weighted trajectory mean [B,T,C]."""
    w = _samples_weights(samples, weights)
    return (samples * w[:, :, None, None]).sum(1)


def weighted_mean_variance(samples, weights):
    """Population mean and variance [B,T,C] under the trajectory weights."""
    w = _samples_weights(samples, weights)
    mean = (samples * w[:, :, None, None]).sum(1)
    variance = (w[:, :, None, None] * (samples - mean[:, None]).square()).sum(1)
    return mean, variance.clamp_min(0)


def weighted_quantile(samples, weights, quantile):
    """Left-inverse CDF quantile: scalar -> [B,T,C], vector -> [Q,B,T,C].

    A vector of quantile levels is evaluated in one sort and CDF pass.
    Both q=0 and q=1 select positive-mass endpoints.
    """
    w = _samples_weights(samples, weights)
    q = torch.as_tensor(quantile, device=samples.device, dtype=samples.dtype)
    scalar = q.ndim == 0
    if scalar:
        q = q[None]
    if (q.ndim != 1 or len(q) == 0 or not torch.isfinite(q).all()
            or (q < 0).any() or (q > 1).any()):
        raise ValueError("quantile must be a scalar or vector in [0,1]")
    values, sorted_weights = _sorted_distribution(samples, w)
    result = _quantiles_from_sorted(values, sorted_weights, q)
    return result[0] if scalar else result


def _crps_from_sorted(values, sorted_weights, target):
    first = (sorted_weights * (values - target[:, None]).abs()).sum(1)
    # Half of E|X-X'| is the integral of CDF(x)(1-CDF(x)) between adjacent
    # support points. Differences avoid cancellation of large x*prefix sums.
    cdf = sorted_weights.cumsum(1)[:, :-1].clamp(0, 1)
    adjacent = (values[:, 1:] - values[:, :-1]).clamp_min(0)
    half_pair = (adjacent * cdf * (1-cdf)).sum(1)
    return first - half_pair, half_pair


def weighted_empirical_crps(samples, target, weights):
    """Exact weighted empirical CRPS at each [B,T,C] position."""
    w = _samples_weights(samples, weights)
    truth = _target(samples, target, "target")
    values, sorted_weights = _sorted_distribution(samples, w)
    return _crps_from_sorted(values, sorted_weights, truth)[0]


def weighted_energy_score(samples, target, weights, *, trajectory_chunk_size=32):
    """Exact all-pairs weighted trajectory Energy Score, one value per B.

    Pairwise Euclidean distances use norm identities and batched matrix
    products. The largest temporary pair matrix is [B,chunk,S], not [B,S,S]
    and never [B,chunk,S,T,C].
    """
    w = _samples_weights(samples, weights)
    truth = _target(samples, target, "target")
    if not isinstance(trajectory_chunk_size, int) or trajectory_chunk_size < 1:
        raise ValueError("trajectory_chunk_size must be a positive integer")
    # Distances are translation invariant. Center first to keep dot products
    # small when all trajectories have a large common physical level.
    paths = (samples-truth[:, None]).flatten(2)
    first = (paths.norm(dim=-1) * w).sum(1)
    squared_norm = paths.square().sum(-1)
    pair = torch.zeros_like(first)
    for start in range(0, samples.shape[1], trajectory_chunk_size):
        stop = min(samples.shape[1], start + trajectory_chunk_size)
        dot = torch.bmm(paths[:, start:stop], paths.transpose(1, 2))
        squared_distance = (squared_norm[:, start:stop, None]
                            + squared_norm[:, None, :] - 2 * dot).clamp_min(0)
        local = torch.arange(stop-start, device=samples.device)
        squared_distance[:, local, start+local] = 0
        distances = squared_distance.sqrt()
        pair = pair + (distances * w[:, start:stop, None] * w[:, None, :]).sum((1, 2))
    return first - .5 * pair


@torch.no_grad()
def weighted_probabilistic_metrics(samples, target, point, weights,
                                   *, trajectory_chunk_size=32):
    """Weighted analogue of ``tools.evaluate_fpem_probabilistic`` metrics.

    The weights are probabilities of complete paths; no equal-weight score
    is substituted. All scalar and per-sample metrics are torch tensors.
    ``sample_diversity`` is the exact weighted expected |X-X'| per scalar,
    replacing the legacy unweighted first-two-path diagnostic.
    """
    w = _samples_weights(samples, weights)
    truth = _target(samples, target, "target")
    point = _target(samples, point, "point")
    mean = (samples * w[:, :, None, None]).sum(1)
    variance = (w[:, :, None, None] * (samples - mean[:, None]).square()).sum(1)
    values, sorted_weights = _sorted_distribution(samples, w)
    crps, half_pair = _crps_from_sorted(values, sorted_weights, truth)
    quantiles = torch.arange(1, 20, device=samples.device,
                             dtype=samples.dtype) / 20
    intervals = torch.tensor([.025, .25, .5, .75, .9, .975],
                             device=samples.device, dtype=samples.dtype)
    all_quantiles = torch.cat((quantiles, intervals))
    forecast_q = _quantiles_from_sorted(values, sorted_weights, all_quantiles)
    q_count = len(quantiles)
    forecast_intervals = forecast_q[q_count:]
    lower, lo50, median, hi50, hi80, upper = forecast_intervals
    # The 80% lower endpoint is q=.1 and already on the 19-quantile grid.
    lo80 = forecast_q[1]
    error = truth.unsqueeze(0) - forecast_q[:q_count]
    pinball = torch.maximum(
        quantiles[:, None, None, None] * error,
        (quantiles[:, None, None, None] - 1) * error)
    quantile_crps_raw = 2 * pinball.mean()
    target_abs_sum = truth.abs().sum((1, 2)).clamp_min(1e-8)
    probts_crps = (2 * pinball.sum((2, 3)) / target_abs_sum[None]).mean(0)
    denominator = truth.abs().mean().clamp_min(1e-8)
    wis_numerator = .5 * (median-truth).abs()
    for alpha, lo, hi in ((.5, lo50, hi50), (.2, lo80, hi80), (.05, lower, upper)):
        interval = (hi-lo) + (2/alpha) * (
            (lo-truth).clamp_min(0) + (truth-hi).clamp_min(0))
        wis_numerator = wis_numerator + (alpha/2) * interval
    wis = wis_numerator / 3.5
    coverage = ((truth >= lower) & (truth <= upper)).to(samples.dtype)
    width = upper-lower
    point_error = (point-truth).square().mean((1, 2))
    mean_error = (mean-truth).square().mean((1, 2))
    if samples.shape[2] > 1:
        boundary = (samples[:, :, 1:] - samples[:, :, :-1]).abs().amax((2, 3))
        max_jump = boundary.masked_fill(w == 0, -torch.inf).amax()
    else:
        max_jump = samples.new_zeros(())
    energy = weighted_energy_score(
        samples, truth, w, trajectory_chunk_size=trajectory_chunk_size)
    return {
        "inv_MSE":point_error.mean(),
        "inv_MAE":(point-truth).abs().mean(),
        "point_MSE":point_error.mean(),
        "point_MAE":(point-truth).abs().mean(),
        "mean_MSE":mean_error.mean(),
        "mean_MAE":(mean-truth).abs().mean(),
        "median_NMAE":(median-truth).abs().mean()/denominator,
        "CRPS_empirical":crps.mean(),
        "CRPS":crps.mean(),
        "quantile_CRPS_normalized":quantile_crps_raw/denominator,
        "ProbTS_CRPS":probts_crps.mean(),
        "ProbTS_CRPS_per_sample":probts_crps,
        "PICP_95":coverage.mean(),
        "MPIW_95":width.mean(),
        "WIS":wis.mean(),
        "EnergyScore":energy.mean(),
        "sample_std_mean":variance.clamp_min(0).sqrt().mean(),
        "correction_win_rate":(mean_error<point_error).to(samples.dtype).mean(),
        "sample_diversity":(2*half_pair).mean(),
        "max_boundary_jump":max_jump,
        "crps_per_sample":crps.mean((1, 2)),
        "coverage_per_sample":coverage.mean((1, 2)),
        "width_per_sample":width.mean((1, 2)),
        "coverage_per_horizon":coverage.mean((0, 2)),
        "width_per_horizon":width.mean((0, 2)),
        "quantile_crps_raw":quantile_crps_raw,
        "target_abs_mean":denominator,
    }
