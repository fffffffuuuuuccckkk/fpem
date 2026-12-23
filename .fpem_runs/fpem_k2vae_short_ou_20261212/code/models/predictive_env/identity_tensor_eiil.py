"""Historical full-output Identity Tensor EIIL and the reusable history-only Router.

New FPEM training uses ``original_eiil.fit_original_eiil`` (binary scalar
probe and author-style autograd). This historical teacher is retained only
for mathematical reproduction of old experiments, not formal discovery.

One forecasting *window* receives one soft environment assignment
``q[i,k]``.  ``broadcast_sample_q`` is the explicit adapter for the legacy
flattened ``[window, channel]`` F03 records.

The frozen prediction ``p`` and truth ``y`` are TRAIN-only, shaped [N,T,C].
For an elementwise identity multiplier, the per-sample gradient tensor is
``g_i[t,c] = 2 * (p_i[t,c] - y_i[t,c]) * p_i[t,c] / (T*C)``.
We maximize ``sum_k ||sum_i q_ik g_i / sum_i q_ik||_F^2`` minus a soft-mass
balance penalty.  Both the objective and its analytic logits gradient use
two exact streaming passes over windows: no [N,T,C] gradient cache or
autograd graph across the dataset is created.  NumPy memmaps are supported.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_ENV_NUM = 3
IDENTITY_TENSOR_EIIL_PROTOCOL = "identity_tensor_eiil_sample_level_v2"
IDENTITY_TENSOR_GRADIENT_TYPE = "full_output_identity_multiplier_mse_gradient"
IDENTITY_TENSOR_MASS_EPSILON = 1e-12


def _validate_forecasts(prediction: Any, target: Any) -> tuple[int, int, int]:
    if not hasattr(prediction, "shape") or not hasattr(target, "shape"):
        raise TypeError("prediction and target must be indexable [N,T,C] arrays")
    if tuple(prediction.shape) != tuple(target.shape) or len(prediction.shape) != 3:
        raise ValueError("prediction and target must share [N,T,C] shape")
    n, horizon, channels = map(int, prediction.shape)
    if min(n, horizon, channels) < 1:
        raise ValueError("prediction and target dimensions must be positive")
    return n, horizon, channels


def _chunk_size(requested: int, dimensions: int, max_elements: int) -> int:
    if requested < 1 or max_elements < 1:
        raise ValueError("chunk_size and max_chunk_elements must be positive")
    return max(1, min(requested, max_elements // dimensions))


def identity_tensor_calibration(horizon: int, channels: int) -> torch.Tensor:
    """Fixed, exactly-one probe B[T,C]; not a model parameter or optimization variable."""
    if min(int(horizon), int(channels)) < 1:
        raise ValueError("horizon and channels must be positive")
    return torch.ones((int(horizon), int(channels)), dtype=torch.float64, device="cpu")


def _full_output_gradient(prediction, target, calibration):
    p = torch.as_tensor(prediction).detach().to(device="cpu", dtype=torch.float64)
    y = torch.as_tensor(target).detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError("prediction and target must be finite")
    g = 2.0 * (calibration * p - y) * p / calibration.numel()
    if not torch.isfinite(g).all():
        raise FloatingPointError("nonfinite full-output Identity Tensor EIIL gradient")
    return g


def identity_tensor_gradient(prediction, target) -> torch.Tensor:
    """Analytic dR_i/dB at B=1 for every sample; returns complete [N,T,C].

    The production objective uses the same function chunkwise to avoid caching
    the full dataset gradient; this convenience API is for small diagnostics.
    """
    _, horizon, channels = _validate_forecasts(prediction, target)
    return _full_output_gradient(prediction, target, identity_tensor_calibration(horizon, channels))


def _gradient_chunk(prediction, target, start, stop, calibration):
    # Flatten is only a lossless coordinate reshape for BLAS. No sample,
    # horizon or channel reductions are performed on individual gradients.
    return _full_output_gradient(prediction[start:stop], target[start:stop], calibration).reshape(
        stop - start, calibration.numel())


def identity_tensor_objective_and_logit_grad(
    prediction, target, logits, *, balance_weight: float = 1.0,
    chunk_size: int = 64, max_chunk_elements: int = 2_000_000,
):
    """Return exact full-dataset objective, analytic d(objective)/d(logits), diagnostics.

    The balance term is ``balance_weight * sum_k(mean_i q_ik - 1/K)^2``.
    Gradient rows are [N,K], in float64 on CPU.  The memory ceiling is
    approximately O(K*T*C + min(chunk_size, max_elements/(T*C))*T*C + N*K).
    """
    n, horizon, channels = _validate_forecasts(prediction, target)
    dimensions = horizon * channels
    z = torch.as_tensor(logits).detach().to(device="cpu", dtype=torch.float64)
    if z.ndim != 2 or z.shape[0] != n or z.shape[1] < 2:
        raise ValueError("logits must be [N,K] with K >= 2")
    if not torch.isfinite(z).all():
        raise ValueError("logits must be finite")
    if not math.isfinite(balance_weight) or balance_weight < 0:
        raise ValueError("balance_weight must be finite and nonnegative")
    batch = _chunk_size(int(chunk_size), dimensions, int(max_chunk_elements))
    q = torch.softmax(z, dim=1)
    mass = q.sum(0)
    denominator = mass + IDENTITY_TENSOR_MASS_EPSILON
    calibration = identity_tensor_calibration(horizon, channels)
    sufficient = torch.zeros((q.shape[1], dimensions), dtype=torch.float64)
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        gradients = _gradient_chunk(prediction, target, start, stop, calibration)
        sufficient.add_(q[start:stop].T @ gradients)
    # The same additive epsilon is used in both objective and derivative;
    # using a clamp on mass would require a piecewise denominator derivative.
    means = sufficient / denominator[:, None]
    norms = means.square().sum(1)
    mass_fraction = mass / n
    balance = (mass_fraction - 1.0 / q.shape[1]).square().sum()
    conflict = norms.sum()
    objective = conflict - balance_weight * balance
    grad_logits = torch.empty_like(q)
    balance_grad = (2.0 * balance_weight / n) * (mass_fraction - 1.0 / q.shape[1])
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        gradients = _gradient_chunk(prediction, target, start, stop, calibration)
        dot = gradients @ means.T
        grad_q = 2.0 * (dot - norms[None, :]) / denominator[None, :]
        grad_q -= balance_grad[None, :]
        probabilities = q[start:stop]
        grad_logits[start:stop] = probabilities * (
            grad_q - (probabilities * grad_q).sum(1, keepdim=True))
    diagnostics = {
        "objective": float(objective),
        "conflict": float(conflict),
        "balance": float(balance),
        "environment_mass_fraction": mass_fraction.tolist(),
        "mean_gradient_norm_squared": norms.tolist(),
        "chunk_size_effective": batch,
    }
    if not torch.isfinite(objective) or not torch.isfinite(grad_logits).all():
        raise FloatingPointError("nonfinite Identity Tensor EIIL logits gradient")
    return float(objective), grad_logits, diagnostics


class IdentityTensorEIIL:
    """Deterministic Adam optimizer for sample-level soft TRAIN assignments."""

    def __init__(self, env_num=DEFAULT_ENV_NUM, steps=100, lr=.1, balance_weight=1.0,
                 seed=2021, chunk_size=64, max_chunk_elements=2_000_000):
        if int(env_num) < 2 or int(steps) < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("env_num >= 2, steps > 0 and lr > 0 required")
        if not math.isfinite(balance_weight) or balance_weight < 0:
            raise ValueError("balance_weight must be finite and nonnegative")
        if int(chunk_size) < 1 or int(max_chunk_elements) < 1:
            raise ValueError("chunk limits must be positive")
        self.env_num = int(env_num)
        self.steps = int(steps)
        self.lr = float(lr)
        self.balance_weight = float(balance_weight)
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.max_chunk_elements = int(max_chunk_elements)
        self.q_: np.ndarray | None = None
        self.logits_: torch.Tensor | None = None
        self.fit_info_: dict | None = None

    def fit(self, prediction, target, *, source_split="train", sample_id=None):
        if str(source_split).lower() != "train":
            raise ValueError("Identity Tensor EIIL teacher is TRAIN-only")
        n, horizon, channels = _validate_forecasts(prediction, target)
        if sample_id is not None:
            ids = np.asarray(sample_id)
            if ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer) or (np.diff(ids) <= 0).any():
                raise ValueError("sample_id must be strictly increasing [N] TRAIN window IDs")
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        logits = nn.Parameter(.01 * torch.randn(n, self.env_num,
                                               generator=generator, dtype=torch.float64))
        optimizer = torch.optim.Adam([logits], lr=self.lr)
        trace = []
        for step in range(1, self.steps + 1):
            objective, gradient, info = identity_tensor_objective_and_logit_grad(
                prediction, target, logits, balance_weight=self.balance_weight,
                chunk_size=self.chunk_size,
                max_chunk_elements=self.max_chunk_elements)
            optimizer.zero_grad(set_to_none=True)
            logits.grad = -gradient  # Adam minimizes; teacher maximizes.
            optimizer.step()
            trace.append({"step": step, "objective_before_update": objective,
                          "conflict_before_update": info["conflict"],
                          "balance_before_update": info["balance"]})
        final_objective, _, final = identity_tensor_objective_and_logit_grad(
            prediction, target, logits, balance_weight=self.balance_weight,
            chunk_size=self.chunk_size, max_chunk_elements=self.max_chunk_elements)
        q = torch.softmax(logits.detach(), dim=1).to(torch.float32).numpy()
        if not np.isfinite(q).all() or not np.allclose(q.sum(1), 1., atol=1e-6):
            raise FloatingPointError("invalid optimized sample assignments")
        self.q_ = q
        self.logits_ = logits.detach().cpu().clone()
        self.fit_info_ = {
            "protocol": IDENTITY_TENSOR_EIIL_PROTOCOL,
            "gradient_type": IDENTITY_TENSOR_GRADIENT_TYPE,
            "gradient_formula": "2*(prediction-target)*prediction/(T*C)",
            "gradient_shape": [n, horizon, channels],
            "calibration_shape": [horizon, channels],
            "calibration_initialization": "all_ones_fixed",
            "objective": "sum_k ||sum_i(q_ik*g_i)/(sum_i(q_ik)+eps)||_F^2 - balance_weight*sum_k(mean_i(q_ik)-1/K)^2",
            "mass_epsilon": IDENTITY_TENSOR_MASS_EPSILON,
            "source_split": "TRAIN_only", "sample_count": n,
            "horizon": horizon, "channels": channels, "env_num": self.env_num,
            "steps": self.steps, "lr": self.lr,
            "balance_weight": self.balance_weight, "seed": self.seed,
            "final_objective": final_objective,
            "final_conflict": final["conflict"],
            "final_balance": final["balance"],
            "environment_mass_fraction": final["environment_mass_fraction"],
            "mean_gradient_norm_squared": final["mean_gradient_norm_squared"],
            "chunk_size_effective": final["chunk_size_effective"],
            "trace": trace,
        }
        return self


def fit_identity_tensor_teacher(prediction, target, **kwargs):
    """Fit TRAIN-only full-output teacher; return ``(q[N,K], diagnostics)``."""
    fit_kwargs = {name: kwargs.pop(name) for name in ("source_split", "sample_id")
                  if name in kwargs}
    teacher = IdentityTensorEIIL(**kwargs).fit(prediction, target, **fit_kwargs)
    return teacher.q_, teacher.fit_info_


def broadcast_sample_q(q, channels: int, *, flatten=True):
    """Repeat one window assignment across channels for legacy F03/R3 rows.

    ``flatten=True`` returns [N*C,K] in [window,channel] order. False returns
    [N,C,K]. No variable-specific environment is inferred by this adapter.
    """
    if int(channels) < 1:
        raise ValueError("channels must be positive")
    if isinstance(q, torch.Tensor):
        if q.ndim != 2 or q.shape[1] < 2:
            raise ValueError("q must be [N,K]")
        if (not torch.isfinite(q).all() or (q < 0).any()
                or not torch.allclose(q.sum(1), torch.ones_like(q[:,0]), atol=1e-5)):
            raise ValueError("q must be finite normalized soft assignments")
        result = q[:, None, :].expand(-1, int(channels), -1)
        return result.reshape(-1, q.shape[1]) if flatten else result
    value = np.asarray(q)
    if value.ndim != 2 or value.shape[1] < 2:
        raise ValueError("q must be [N,K]")
    if (not np.isfinite(value).all() or (value < 0).any()
            or not np.allclose(value.sum(1), 1., atol=1e-5)):
        raise ValueError("q must be finite normalized soft assignments")
    result = np.broadcast_to(value[:, None, :],
                             (len(value), int(channels), value.shape[1]))
    return np.ascontiguousarray(result.reshape(-1, value.shape[1]) if flatten else result)


def reshape_flat_history_keys(flat_keys, channels: int):
    """Convert legacy [N*C,64] key rows into sample-level [N,C,64]."""
    keys = np.asarray(flat_keys, dtype=np.float32)
    if keys.ndim != 2 or keys.shape[1] != 64 or int(channels) < 1 or len(keys) % int(channels):
        raise ValueError("flat_keys must be [N*C,64] in window/channel order")
    return keys.reshape(-1, int(channels), 64)


def router_history_features(history_keys):
    """The existing channel summary, also usable for exact streamed Router fitting."""
    if history_keys.ndim!=3 or min(history_keys.shape)<1 or not torch.isfinite(history_keys).all():
        raise ValueError("history_keys must be finite nonempty [N,C,D]")
    return torch.cat((history_keys.mean(1),history_keys.var(1,unbiased=False).add(1e-8).sqrt(),
                      history_keys.amin(1),history_keys.amax(1)),dim=-1)


class SampleHistoryRouter(nn.Module):
    """One history-only soft environment distribution per forecasting window."""

    def __init__(self, key_dim=64, hidden_dim=64, env_num=DEFAULT_ENV_NUM):
        super().__init__()
        if min(int(key_dim), int(hidden_dim), int(env_num)) < 1 or int(env_num) < 2:
            raise ValueError("positive dimensions and env_num >= 2 required")
        self.key_dim, self.hidden_dim, self.env_num = map(int, (key_dim, hidden_dim, env_num))
        self.network = nn.Sequential(
            nn.Linear(4 * self.key_dim, self.hidden_dim), nn.Tanh(),
            nn.Linear(self.hidden_dim, self.env_num))

    def config(self):
        return {"key_dim": self.key_dim, "hidden_dim": self.hidden_dim,
                "env_num": self.env_num}

    def forward(self, history_keys):
        keys = torch.as_tensor(history_keys, dtype=torch.float32,
                               device=self.network[0].weight.device)
        if keys.ndim != 3 or keys.shape[1] < 1 or keys.shape[2] != self.key_dim:
            raise ValueError("history_keys must be [N,C,key_dim]")
        # Channel aggregation avoids a C-dependent, potentially huge input
        # layer, while retaining each event's historical heterogeneity.
        return self.network(router_history_features(keys))


def fit_history_router(history_keys, teacher_q, *, seed=2021, epochs=30,
                       lr=.01, batch_size=256, hidden_dim=64, weight_decay=1e-4,
                       source_split="train", max_batch_elements=2_000_000,
                       summarized_channels=None):
    """Fit observed-history keys, or their exact precomputed [N,4D] summaries."""
    if str(source_split).lower() != "train":
        raise ValueError("sample history router fitting is TRAIN-only")
    keys = np.asarray(history_keys, dtype=np.float32)
    q = np.asarray(teacher_q, dtype=np.float32)
    summarized=summarized_channels is not None
    if summarized:
        if keys.ndim!=2 or min(keys.shape)<1 or keys.shape[1]%4 or int(summarized_channels)<1:
            raise ValueError("precomputed Router summaries must be [N,4D] with original channel count")
        key_dim,channels=keys.shape[1]//4,int(summarized_channels)
    else:
        if keys.ndim!=3 or min(keys.shape)<1:
            raise ValueError("history_keys must be nonempty [N,C,D]")
        key_dim,channels=keys.shape[2],keys.shape[1]
    if q.ndim != 2 or len(q) != len(keys) or q.shape[1] < 2:
        raise ValueError("teacher_q must be [N,K] aligned with history_keys")
    if (not np.isfinite(keys).all() or not np.isfinite(q).all()
            or (q < 0).any() or not np.allclose(q.sum(1), 1., atol=1e-5)):
        raise ValueError("history keys/teacher q must be finite and q normalized")
    if (min(int(epochs), int(batch_size), int(max_batch_elements)) < 1
            or not math.isfinite(lr) or lr <= 0):
        raise ValueError("epochs/batch_size/max_batch_elements/lr must be positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative")
    with torch.random.fork_rng(devices=[]):
        # Only the CPU student needs a seed; do not perturb unrelated CUDA RNGs.
        torch.random.default_generator.manual_seed(int(seed))
        router = SampleHistoryRouter(key_dim, hidden_dim, q.shape[1])
    optimizer = torch.optim.Adam(router.parameters(), lr=lr, weight_decay=weight_decay)
    order_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    input_tensor = torch.from_numpy(keys)
    target_tensor = torch.from_numpy(q)
    effective_batch_size = max(1, min(int(batch_size),
                                      int(max_batch_elements) // (channels * key_dim)))
    predict=router.network if summarized else router
    trace = []
    for epoch in range(1, int(epochs) + 1):
        router.train()
        order = torch.randperm(len(keys), generator=order_rng)
        for indices in order.split(effective_batch_size):
            logits = predict(input_tensor[indices])
            loss = soft_label_cross_entropy(logits, target_tensor[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite history router loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        router.eval()
        total_ce = 0.
        total_kl = 0.
        with torch.no_grad():
            for start in range(0, len(keys), effective_batch_size):
                stop = min(len(keys), start + effective_batch_size)
                target = target_tensor[start:stop]
                log_p = F.log_softmax(predict(input_tensor[start:stop]), dim=-1)
                total_ce += float(-(target * log_p).sum())
                total_kl += float((target * (target.clamp_min(1e-12).log() - log_p)).sum())
        trace.append({"epoch": epoch,
                      "train_soft_cross_entropy": total_ce / len(keys),
                      "train_soft_KL": total_kl / len(keys)})
    # This student is a fixed history-only environment classifier once fitted.
    router.eval().cpu().requires_grad_(False)
    info = {"protocol": "sample_history_router_v1", "source": "history_keys_only",
            "selection": "fixed_epochs_no_future_or_VAL_tuning",
            "config": router.config(), "seed": int(seed), "epochs": int(epochs),
            "lr": float(lr), "batch_size": int(batch_size),
            "effective_batch_size": effective_batch_size,
            "max_batch_elements": int(max_batch_elements),
            "weight_decay": float(weight_decay), "precomputed_summary":summarized,
            "train_soft_cross_entropy": trace[-1]["train_soft_cross_entropy"],
            "train_soft_KL": trace[-1]["train_soft_KL"], "trace": trace}
    return router, info


@torch.no_grad()
def route_history_router(router: SampleHistoryRouter, history_keys,
                         *, batch_size=1024, max_batch_elements=2_000_000) -> np.ndarray:
    """Infer sample q from history only, never from forecast target/residual."""
    if min(int(batch_size), int(max_batch_elements)) < 1:
        raise ValueError("batch_size/max_batch_elements must be positive")
    keys = np.asarray(history_keys, dtype=np.float32)
    if keys.ndim != 3 or keys.shape[0] < 1 or keys.shape[1] < 1 or keys.shape[2] != router.key_dim:
        raise ValueError("history_keys must be [N,C,key_dim]")
    effective_batch_size = max(1, min(int(batch_size),
                                      int(max_batch_elements) // (keys.shape[1] * keys.shape[2])))
    router.eval()
    parts = []
    for start in range(0, len(keys), effective_batch_size):
        logits = router(torch.from_numpy(np.ascontiguousarray(keys[start:start+effective_batch_size])))
        parts.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(parts, axis=0)


def router_checkpoint(router: SampleHistoryRouter, info: dict | None = None):
    """Self-contained, CPU-only state and exact reconstruction configuration."""
    return {"protocol": "sample_history_router_v1", "config": router.config(),
            "state_dict": {key: value.detach().cpu().clone()
                           for key, value in router.state_dict().items()},
            "fit_info": info}


def load_history_router(payload):
    if not isinstance(payload, dict) or payload.get("protocol") != "sample_history_router_v1":
        raise ValueError("unsupported sample history router checkpoint")
    # Initialization is overwritten by the checkpoint and should not otherwise
    # alter a downstream optimizer's random sequence.
    with torch.random.fork_rng(devices=[]):
        router = SampleHistoryRouter(**payload["config"])
    router.load_state_dict(payload["state_dict"], strict=True)
    return router.cpu().eval().requires_grad_(False)


def soft_label_cross_entropy(logits, teacher_q):
    """-E_q log p; same parameter gradient as KL(q||p), without q entropy."""
    return -(teacher_q * F.log_softmax(logits, dim=-1)).sum(-1).mean()
