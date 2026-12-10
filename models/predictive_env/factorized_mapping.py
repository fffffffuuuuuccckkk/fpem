"""Shared gradient-factor extraction and one-basis variation correction.

This is an opt-in FPEM path.  The existing EIIL teacher q is used only while
fitting TRAIN statistics; no environment router or environment expert is
needed at inference time.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _window_forecasts(record: dict[str, Any], channels: int):
    shift = np.asarray(record.get("shift", 0.0), dtype=np.float32)
    prediction_source = (record["a0_native"] if "a0_native" in record
                         else np.asarray(record["a0"], dtype=np.float32) + shift)
    target_source = (record["truth_native"] if "truth_native" in record
                     else np.asarray(record["y"], dtype=np.float32) + shift)
    prediction = np.asarray(prediction_source, dtype=np.float32)
    target = np.asarray(target_source, dtype=np.float32)
    if prediction.ndim != 2 or target.shape != prediction.shape:
        raise ValueError("a0_native and truth_native must share [N*C,T]")
    if prediction.shape[0] % int(channels):
        raise ValueError("flattened rows must be ordered [window,channel]")
    n = prediction.shape[0] // int(channels)
    horizon = prediction.shape[1]
    p = prediction.reshape(n, channels, horizon).transpose(0, 2, 1)
    y = target.reshape(n, channels, horizon).transpose(0, 2, 1)
    if "start" in record:
        starts = np.asarray(record["start"]).reshape(n, channels)
        if not np.all(starts == starts[:, :1]):
            raise ValueError("window/channel row ordering is inconsistent")
    return p, y


def _gradient_rows(prediction: np.ndarray, target: np.ndarray,
                   start: int, stop: int) -> np.ndarray:
    """Exact per-window dMSE/dB at B=1, flattened only after differentiation."""
    p = prediction[start:stop].astype(np.float64, copy=False)
    y = target[start:stop].astype(np.float64, copy=False)
    scale = float(p.shape[1] * p.shape[2])
    return (2.0 * (p - y) * p / scale).reshape(stop - start, -1)


def _balanced_sample_weights(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 2 or not np.isfinite(q).all():
        raise ValueError("q must be finite [N,K], K>=2")
    if (q < -1e-8).any() or not np.allclose(q.sum(1), 1.0, atol=2e-4):
        raise ValueError("q must contain normalized soft assignments")
    mass = q.sum(0)
    if (mass <= 1e-8).any():
        raise ValueError("every soft environment must have positive TRAIN mass")
    # This is exactly (1/K) sum_k q_ik / sum_j q_jk.
    weights = (q / mass[None, :]).sum(1) / q.shape[1]
    weights /= weights.sum()
    return weights, mass


def environment_balanced_gradient_pca(
    record: dict[str, Any],
    q: np.ndarray,
    channels: int,
    factor_dim: int = 8,
    chunk_size: int = 128,
    oversample: int = 8,
    power_iterations: int = 2,
    seed: int = 2021,
):
    """Fit the top-M eigen-directions of the environment-balanced gradient covariance.

    A randomized, streamed SVD avoids constructing the potentially large
    (T*C)-by-(T*C) covariance matrix.
    """
    prediction, target = _window_forecasts(record, channels)
    n, horizon, c = prediction.shape
    q = np.asarray(q, dtype=np.float64)
    if q.shape[0] != n:
        raise ValueError("TRAIN q and forecast windows are not aligned")
    if min(int(factor_dim), int(chunk_size)) < 1 or int(oversample) < 0:
        raise ValueError("factor_dim/chunk_size must be positive and oversample nonnegative")
    if int(power_iterations) < 0:
        raise ValueError("power_iterations must be nonnegative")
    weights, mass = _balanced_sample_weights(q)
    dim = horizon * c
    m = min(int(factor_dim), n, dim)
    ell = min(min(n, dim), m + int(oversample))
    if m < 1 or ell < m:
        raise ValueError("not enough samples/output dimensions for requested factors")

    # Environment-specific gradient means and their equally weighted center.
    env_sum = np.zeros((q.shape[1], dim), dtype=np.float64)
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        g = _gradient_rows(prediction, target, start, stop)
        env_sum += q[start:stop].T @ g
    env_mean = env_sum / mass[:, None]
    center = env_mean.mean(0)

    rng = np.random.default_rng(int(seed))
    omega = rng.standard_normal((dim, ell), dtype=np.float64)

    def centered_weighted(start, stop):
        g = _gradient_rows(prediction, target, start, stop)
        return (g - center[None, :]) * np.sqrt(weights[start:stop, None])

    # Randomized range finder: Y = X Omega.
    y_range = np.empty((n, ell), dtype=np.float64)
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        y_range[start:stop] = centered_weighted(start, stop) @ omega
    q_range, _ = np.linalg.qr(y_range, mode="reduced")

    # Subspace iterations improve the leading eigenspace without a D-by-D matrix.
    for _ in range(int(power_iterations)):
        z_range = np.zeros((dim, q_range.shape[1]), dtype=np.float64)
        for start in range(0, n, chunk_size):
            stop = min(n, start + chunk_size)
            z_range += centered_weighted(start, stop).T @ q_range[start:stop]
        z_range, _ = np.linalg.qr(z_range, mode="reduced")
        y_range = np.empty((n, z_range.shape[1]), dtype=np.float64)
        for start in range(0, n, chunk_size):
            stop = min(n, start + chunk_size)
            y_range[start:stop] = centered_weighted(start, stop) @ z_range
        q_range, _ = np.linalg.qr(y_range, mode="reduced")

    # Small matrix B = Q^T X; its right singular vectors are PCA directions.
    small = np.zeros((q_range.shape[1], dim), dtype=np.float64)
    total_variance = 0.0
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        x = centered_weighted(start, stop)
        small += q_range[start:stop].T @ x
        total_variance += float(np.square(x).sum())
    _, singular, vh = np.linalg.svd(small, full_matrices=False)
    basis = vh[:m].T.copy()

    # Fix eigenvector signs for reproducible checkpoints and factor labels.
    for j in range(m):
        pivot = int(np.argmax(np.abs(basis[:, j])))
        if basis[pivot, j] < 0:
            basis[:, j] *= -1.0

    eigenvalues = np.square(singular[:m])
    explained = float(eigenvalues.sum() / max(total_variance, 1e-12))
    labels = np.empty((n, m), dtype=np.float32)
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        g = _gradient_rows(prediction, target, start, stop)
        labels[start:stop] = ((g - center[None, :]) @ basis).astype(np.float32)

    info = {
        "method": "environment_balanced_randomized_gradient_pca",
        "gradient_formula": "2*(A0_native-truth_native)*A0_native/(T*C)",
        "gradient_shape": [n, horizon, c],
        "environment_count": int(q.shape[1]),
        "environment_mass": mass.tolist(),
        "factor_dim": int(m),
        "output_gradient_dim": int(dim),
        "eigenvalues": eigenvalues.tolist(),
        "captured_variance_ratio_approx": explained,
        "randomized_oversample": int(oversample),
        "power_iterations": int(power_iterations),
        "chunk_size": int(chunk_size),
        "seed": int(seed),
    }
    return {
        "center": center.astype(np.float32),
        "basis": basis.astype(np.float32),
        "labels": labels,
        "eigenvalues": eigenvalues.astype(np.float32),
        "sample_weights": weights.astype(np.float32),
        "info": info,
    }


def project_gradient_factors(
    record: dict[str, Any],
    center: np.ndarray,
    basis: np.ndarray,
    channels: int,
    chunk_size: int = 128,
) -> np.ndarray:
    """Project TRAIN/VAL gradient responses onto a frozen TRAIN PCA basis."""
    prediction, target = _window_forecasts(record, channels)
    center = np.asarray(center, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != prediction.shape[1] * prediction.shape[2]:
        raise ValueError("PCA basis output dimension differs from forecast shape")
    labels = np.empty((len(prediction), basis.shape[1]), dtype=np.float32)
    for start in range(0, len(prediction), chunk_size):
        stop = min(len(prediction), start + chunk_size)
        g = _gradient_rows(prediction, target, start, stop)
        labels[start:stop] = ((g - center[None, :]) @ basis).astype(np.float32)
    return labels


class FactorPredictor(nn.Module):
    """Small history-to-gradient-factor regressor; output factors are signed."""
    def __init__(self, input_dim: int, factor_dim: int, hidden_dim: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        if min(int(input_dim), int(factor_dim), int(hidden_dim)) < 1:
            raise ValueError("factor predictor dimensions must be positive")
        self.input_dim = int(input_dim)
        self.factor_dim = int(factor_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.factor_dim),
        )

    def forward(self, features):
        return self.network(features)

    def config(self):
        return {
            "input_dim": self.input_dim,
            "factor_dim": self.factor_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
        }


def fit_factor_predictor(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    *,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    seed: int = 2021,
    device: str | torch.device = "cpu",
):
    """Fit a(H) to TRAIN gradient-factor labels; select the checkpoint on VAL."""
    x_train = np.asarray(train_features, dtype=np.float32)
    y_train = np.asarray(train_targets, dtype=np.float32)
    x_val = np.asarray(val_features, dtype=np.float32)
    y_val = np.asarray(val_targets, dtype=np.float32)
    if (x_train.ndim != 2 or x_val.ndim != 2 or x_train.shape[1] != x_val.shape[1]
            or y_train.ndim != 2 or y_val.ndim != 2
            or len(x_train) != len(y_train) or len(x_val) != len(y_val)
            or y_train.shape[1] != y_val.shape[1]):
        raise ValueError("factor train/VAL feature and target shapes are inconsistent")
    if min(len(x_train), len(x_val), int(epochs), int(batch_size)) < 1:
        raise ValueError("factor training needs nonempty TRAIN/VAL and positive sizes")
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("invalid factor optimizer settings")
    mean = x_train.mean(0, dtype=np.float64).astype(np.float32)
    scale = x_train.std(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-5)
    x_train = np.nan_to_num((x_train - mean) / scale, copy=False)
    x_val = np.nan_to_num((x_val - mean) / scale, copy=False)

    device = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = FactorPredictor(x_train.shape[1], y_train.shape[1],
                                hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tx = torch.from_numpy(np.ascontiguousarray(x_train)).to(device)
    ty = torch.from_numpy(np.ascontiguousarray(y_train)).to(device)
    vx = torch.from_numpy(np.ascontiguousarray(x_val)).to(device)
    vy = torch.from_numpy(np.ascontiguousarray(y_val)).to(device)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    trace = []
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = torch.randperm(len(tx), generator=generator)
        for indices in order.split(int(batch_size)):
            indices = indices.to(device)
            prediction = model(tx[indices])
            loss = F.mse_loss(prediction, ty[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite factor regression loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(vx), vy).item())
        trace.append({"epoch": epoch, "val_factor_mse": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("factor predictor did not produce a selected checkpoint")
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)

    def predict(values, batch=1024):
        normalized = np.nan_to_num((np.asarray(values, np.float32) - mean) / scale)
        parts = []
        with torch.no_grad():
            for start in range(0, len(normalized), batch):
                tensor = torch.from_numpy(np.ascontiguousarray(normalized[start:start+batch])).to(device)
                parts.append(model(tensor).cpu().numpy())
        return np.concatenate(parts, axis=0).astype(np.float32)

    info = {
        "best_epoch": best_epoch,
        "best_val_factor_mse": best_loss,
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "input_normalization": "TRAIN_mean_std",
        "trace": trace,
    }
    return model, mean, scale, predict, info


def fit_shared_correction(
    factors: np.ndarray,
    residual: np.ndarray,
    q: np.ndarray,
    ridge_alpha: float,
):
    """Solve one environment-balanced shared D; no per-environment experts."""
    a = np.asarray(factors, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if (a.ndim != 2 or r.ndim != 2 or len(a) != len(r)
            or q.ndim != 2 or len(q) != len(a)):
        raise ValueError("factor/residual/q shapes are inconsistent")
    if not math.isfinite(ridge_alpha) or ridge_alpha < 0:
        raise ValueError("ridge_alpha must be finite and nonnegative")
    weights, mass = _balanced_sample_weights(q)
    gram = a.T @ (weights[:, None] * a)
    rhs = a.T @ (weights[:, None] * r)
    ridge_scale = max(float(np.trace(gram)) / max(a.shape[1], 1), 1e-12)
    effective_ridge = float(ridge_alpha) * ridge_scale
    regularized = gram + effective_ridge * np.eye(a.shape[1])
    try:
        coefficients = np.linalg.solve(regularized, rhs)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(regularized, rhs, rcond=None)[0]
    matrix = coefficients.T.astype(np.float32)
    fitted = a @ coefficients
    error = r - fitted
    weighted_mse = float(np.sum(weights[:, None] * np.square(error)) / r.shape[1])
    info = {
        "ridge_alpha": float(ridge_alpha),
        "ridge_scale": ridge_scale,
        "effective_ridge": effective_ridge,
        "environment_mass": mass.tolist(),
        "environment_balanced_weights": "mean_k(q_ik / sum_j q_jk)",
        "weighted_residual_mse": weighted_mse,
        "factor_dim": int(a.shape[1]),
        "output_dim": int(r.shape[1]),
    }
    return matrix, info


def point_metrics(prediction: np.ndarray, truth: np.ndarray):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return {"mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))}


def crps_from_samples(samples: np.ndarray, truth: np.ndarray):
    """Empirical CRPS using sorted samples; samples are [N,S,T,C]."""
    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.ndim != 4 or y.shape != (x.shape[0], x.shape[2], x.shape[3]) or x.shape[1] < 2:
        raise ValueError("CRPS expects samples [N,S,T,C] and truth [N,T,C]")
    first = np.abs(x - y[:, None]).mean(axis=1)
    ordered = np.sort(x, axis=1)
    s = x.shape[1]
    coeff = (2.0 * np.arange(1, s + 1, dtype=np.float64) - s - 1.0).reshape(1, s, 1, 1)
    pair = (coeff * ordered).sum(axis=1) / float(s * s)
    return float(np.mean(first - pair))



class FactorizedVariationPredictor:
    """Inference adapter for a saved factorized checkpoint.

    The caller supplies the frozen invariant forecast and the same raw factor
    feature vector used during extraction. The adapter returns point and
    sampled forecasts without requiring q or an environment router.
    """
    def __init__(self, checkpoint: dict[str, Any], device: str | torch.device = "cpu",
                 expected_a0_sha256: str | None = None):
        from .factor_conditioned_flow import FactorConditionedResidualFlow

        if checkpoint.get("format") != "fpem_factor_conditioned_v1":
            raise ValueError("unsupported factorized FPEM checkpoint format")
        if (expected_a0_sha256 is not None
                and checkpoint.get("A0_sha256") != expected_a0_sha256):
            raise ValueError("factorized checkpoint is bound to a different A0 SHA")
        self.device = torch.device(device)
        self.factor_model = FactorPredictor(
            **checkpoint["factor_predictor_config"]
        ).to(self.device)
        self.factor_model.load_state_dict(
            checkpoint["factor_predictor_state_dict"], strict=True
        )
        self.factor_model.eval().requires_grad_(False)
        self.input_mean = torch.as_tensor(
            checkpoint["factor_input_mean"], dtype=torch.float32, device=self.device
        )
        self.input_scale = torch.as_tensor(
            checkpoint["factor_input_scale"], dtype=torch.float32, device=self.device
        ).clamp_min(1e-5)
        self.correction_matrix = torch.as_tensor(
            checkpoint["correction_matrix"], dtype=torch.float32, device=self.device
        )
        self.flow = FactorConditionedResidualFlow(
            **checkpoint["flow_config"]
        ).to(self.device)
        self.flow.load_state_dict(checkpoint["flow_state_dict"], strict=True)
        self.flow.eval().requires_grad_(False)
        self.channels = self.flow.channels
        self.pred_len = self.flow.pred_len

    @torch.no_grad()
    def predict_distribution(
        self,
        factor_features,
        invariant_prediction,
        *,
        num_samples: int = 100,
        generator=None,
        chunk_size: int = 8,
        steps: int = 12,
    ):
        features = torch.as_tensor(
            factor_features, dtype=torch.float32, device=self.device
        )
        invariant = torch.as_tensor(
            invariant_prediction, dtype=torch.float32, device=self.device
        )
        if features.ndim != 2 or features.shape[1] != len(self.input_mean):
            raise ValueError("factor_features must be [B,feature_dim]")
        if invariant.shape != (len(features), self.pred_len, self.channels):
            raise ValueError("invariant_prediction must be [B,T,C]")
        normalized = torch.nan_to_num(
            (features - self.input_mean) / self.input_scale,
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        factors = self.factor_model(normalized)
        delta = (factors @ self.correction_matrix.T).reshape(
            len(features), self.pred_len, self.channels
        )
        point = invariant + delta
        residual = self.flow.sample(
            normalized, factors, num_samples=num_samples,
            generator=generator, chunk_size=chunk_size, steps=steps,
        )
        samples = point[:, None] + residual.permute(0, 1, 3, 2)
        return {
            "factors": factors,
            "correction": delta,
            "point": point,
            "residual_samples": residual,
            "y_samples": samples,
        }
