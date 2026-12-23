"""Environment-balanced gradient factors and their shared linear correction."""
from __future__ import annotations

import torch
from torch import nn

from models.predictive_env.entropy_weighted_r3 import validate_environment_probabilities


class PredictiveFactorProjector(nn.Module):
    """Predict signed factor scores from standardized history features."""

    def __init__(self, input_dim, num_factors):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_factors)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, history):
        return self.linear(history)


class FactorCorrection(nn.Module):
    """Combine full [T,C] correction directions with the same scores per window."""

    def __init__(self, num_factors, horizon, channels):
        super().__init__()
        self.basis = nn.Parameter(torch.zeros(num_factors, horizon, channels))

    def forward(self, activations):
        return torch.einsum("nm,mtc->ntc", activations, self.basis)


@torch.no_grad()
def weighted_response_eigenbasis(read_response, width, q, num_factors, *,
                                 device="cpu", seed=0, exact_limit=512, power_steps=2):
    """Infer leading directions without materializing high-dimensional covariance.

    The row weight is the mean over the normalized soft environment memberships.
    This gives the mean across environment centers and the requested covariance
    about that common center, including differences between environment means.
    """
    q = validate_environment_probabilities(q).to(device=device, dtype=torch.float64)
    if not len(q) or not 1 <= num_factors <= width or (q.sum(0) <= 0).any():
        raise ValueError("the factor rank and positive TRAIN environment masses are required")
    weights = (q / q.sum(0)).mean(1)
    stride = min(256, max(1, 2**20 // width))

    def batches(dtype):
        for start in range(0, len(q), stride):
            rows = slice(start, min(start + stride, len(q)))
            response = torch.as_tensor(read_response(rows), device=device, dtype=dtype)
            if response.shape != (rows.stop - rows.start, width) or not torch.isfinite(response).all():
                raise ValueError("bad TRAIN calibration gradient responses")
            yield response, weights[rows].to(dtype)

    mean = torch.zeros(width, dtype=torch.float64, device=device)
    for response, weight in batches(torch.float64):
        mean.add_(response.T @ weight)
    dtype = torch.float64 if width <= exact_limit else torch.float32
    mean = mean.to(dtype)

    def multiply(matrix):
        result = torch.zeros_like(matrix)
        for response, weight in batches(dtype):
            residual = response - mean
            result.add_(residual.T @ ((residual @ matrix) * weight[:, None]))
        return result

    if width <= exact_limit:
        covariance = multiply(torch.eye(width, dtype=dtype, device=device))
        eigenvalues, directions = torch.linalg.eigh((covariance + covariance.T) * .5)
    else:
        generator = torch.Generator().manual_seed(seed)
        test = torch.randn(width, min(width, num_factors + 8), generator=generator, dtype=dtype).to(device)
        for _ in range(power_steps + 1):
            test = torch.linalg.qr(multiply(test), mode="reduced").Q
        reduced = test.T @ multiply(test)
        eigenvalues, factors = torch.linalg.eigh((reduced + reduced.T) * .5)
        directions = test @ factors
    basis = directions[:, -num_factors:].flip(1)
    pivot = basis.abs().argmax(dim=0)
    signs = torch.sign(basis[pivot, torch.arange(num_factors, device=device)])
    basis = basis * signs
    return mean.float(), basis.float(), eigenvalues[-num_factors:].flip(0).clamp_min(0.).float()
