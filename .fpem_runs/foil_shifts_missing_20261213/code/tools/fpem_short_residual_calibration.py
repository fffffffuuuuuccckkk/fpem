"""Validation-only spread calibration for short-horizon trajectory forecasts."""
from dataclasses import asdict, dataclass
from math import isfinite

import torch


DEFAULT_SPREAD_GRID = (0.5, 0.7, 0.85, 1.0, 1.15, 1.35, 1.65, 2.0)
DRAW_COUNT = 100


def _decoder_for(draws, decoder):
    mean, std = (torch.as_tensor(value, device=draws.device, dtype=draws.dtype)
                 for value in decoder)
    if mean.shape != (draws.shape[-1],) or std.shape != mean.shape:
        raise ValueError("decoder must contain one mean and scale per channel")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("decoder requires finite means and strictly positive scales")
    return mean, std


def _zero_mask_for(draws, mask):
    if mask is None:
        raise ValueError("a TRAIN-derived zero mask is required")
    mask = torch.as_tensor(mask, device=draws.device)
    if mask.dtype != torch.bool or mask.shape != (draws.shape[0], *draws.shape[2:]):
        raise ValueError("expected a boolean zero mask in [B,H,C]")
    return mask


@dataclass(frozen=True)
class ResidualCalibration:
    scale: float = 1.0
    nonnegative: bool = False
    zero_mask: bool = False

    def __post_init__(self):
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("spread scale must be finite and strictly positive")

    @torch.no_grad()
    def apply(self, draws, benchmark_decoder, *, zero_mask=None):
        """Transform standardized [B,100,H,C] draws without changing their order."""
        if draws.ndim != 4 or draws.shape[1] != DRAW_COUNT:
            raise ValueError("expected exactly 100 trajectories in [B,100,H,C]")
        if self.scale != 1.0:
            center = draws.mean(dim=1, keepdim=True)
            draws = center + self.scale * (draws - center)
        if self.nonnegative or self.zero_mask:
            mean, std = _decoder_for(draws, benchmark_decoder)
            zero = -mean / std
            if self.nonnegative:
                draws = draws.clamp_min(zero)
            if self.zero_mask:
                mask = _zero_mask_for(draws, zero_mask)
                draws = torch.where(mask[:, None], zero, draws)
        return draws


class ResidualScaleSearch:
    """Pool window-level normalized CRPS using one shared draw set per VAL batch."""

    def __init__(self, *, scales=DEFAULT_SPREAD_GRID, allow_nonnegative=False,
                 allow_zero_mask=False):
        scales = sorted({1.0, *(float(scale) for scale in scales)},
                        key=lambda scale: (abs(scale - 1.0), scale))
        clip_options = (False, True) if allow_nonnegative else (False,)
        mask_options = (False, True) if allow_zero_mask else (False,)
        self.candidates = [ResidualCalibration(scale, clip, mask)
                           for mask in mask_options for clip in clip_options
                           for scale in scales]
        self.allow_zero_mask = allow_zero_mask
        self._totals = None
        self.windows = 0
        self.masked_positions = 0
        self.total_positions = 0

    @torch.no_grad()
    def update(self, draws, validation_truth, benchmark_decoder, *, zero_mask=None):
        """Accumulate scores from standardized draws and corresponding VAL labels."""
        if draws.ndim != 4 or draws.shape[1] != DRAW_COUNT:
            raise ValueError("expected exactly 100 trajectories in [B,100,H,C]")
        if validation_truth.shape != (draws.shape[0], *draws.shape[2:]) or not len(draws):
            raise ValueError("validation targets must align with [B,H,C]")
        mean, std = _decoder_for(draws, benchmark_decoder)
        mask = _zero_mask_for(draws, zero_mask) if self.allow_zero_mask else None
        target = validation_truth.to(draws) * std + mean
        center = (draws.mean(dim=1) * std + mean).unsqueeze(0)
        levels = torch.arange(1, 20, device=draws.device, dtype=draws.dtype) / 20

        # Retain the interpolation endpoints so clipping is evaluated exactly as
        # clipping individual draws before running the benchmark quantile metric.
        positions = levels * (DRAW_COUNT - 1)
        lower, upper = positions.floor().long(), positions.ceil().long()
        values = draws.sort(dim=1).values.transpose(0, 1)
        lows = values.index_select(0, lower) * std + mean
        highs = values.index_select(0, upper) * std + mean
        fractions = (positions - lower)[:, None, None, None]
        denominator = target.abs().sum(dim=(1, 2)).clamp_min(1e-8)
        levels = levels[:, None, None, None]

        scores = []
        for candidate in self.candidates:
            low, high = lows, highs
            if candidate.scale != 1.0:
                low = center + candidate.scale * (low - center)
                high = center + candidate.scale * (high - center)
            if candidate.nonnegative:
                low, high = low.clamp_min(0.0), high.clamp_min(0.0)
            if candidate.zero_mask:
                low, high = low.masked_fill(mask, 0.0), high.masked_fill(mask, 0.0)
            error = target.unsqueeze(0) - torch.lerp(low, high, fractions)
            pinball = 2 * torch.maximum(levels * error, (levels - 1) * error)
            scores.append((pinball.sum((2, 3)) / denominator[None]).mean(0).sum(dtype=torch.float64))

        scores = torch.stack(scores).cpu()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("nonfinite validation CRPS in spread calibration")
        self._totals = scores if self._totals is None else self._totals + scores
        self.windows += len(draws)
        self.total_positions += validation_truth.numel()
        if mask is not None:
            self.masked_positions += int(mask.sum().item())

    def _scores(self):
        if self._totals is None:
            raise ValueError("spread calibration requires at least one validation window")
        return (self._totals / self.windows).tolist()

    def select(self):
        scores = self._scores()
        best = min(scores)
        tolerance = 1e-7 * max(1.0, abs(best))
        return next(candidate for candidate, score in zip(self.candidates, scores)
                    if score <= best + tolerance)

    def report(self):
        return {"validation_windows": self.windows, "num_samples": DRAW_COUNT,
                "selection_metric": "ProbTS_CRPS", "selected": asdict(self.select()),
                "validation_masked_positions": self.masked_positions,
                "validation_total_positions": self.total_positions,
                "candidates": [{**asdict(candidate), "VAL_ProbTS_CRPS": score}
                               for candidate, score in zip(self.candidates, self._scores())]}
