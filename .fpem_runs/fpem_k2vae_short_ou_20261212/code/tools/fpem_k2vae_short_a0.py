"""Train a TSLib-compatible reference model on prepared short benchmark windows."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from tools.fpem_tslib_data import A0Forecast, load_trusted_checkpoint
from tools.run_predictive_env_iv_patchtst import parse_args as reference_args


def a0_args(args, num_channels):
    """Build the existing reference model with the requested benchmark horizon."""
    original = sys.argv
    try:
        sys.argv = original[:1]
        config = vars(reference_args())
    finally:
        sys.argv = original
    backbone = str(args.backbone).lower()
    if backbone not in ("dlinear", "patchtst", "itransformer", "moderntcn"):
        raise ValueError(f"unsupported short-benchmark A0 backbone {backbone!r}")
    if args.seq_len != args.pred_len or args.pred_len not in (24, 30):
        raise ValueError("short-benchmark A0 requires 24→24 or 30→30 windows")
    exog_enabled = bool(getattr(args, "exog_enabled", False))
    if backbone == "dlinear" and exog_enabled:
        raise ValueError("standard TSLib DLinear does not consume exogenous features")
    config.update(
        backbone=backbone,
        dataset_name=args.dataset_name,
        seed=int(args.seed),
        seq_len=int(args.seq_len),
        pred_len=int(args.pred_len),
        enc_in=int(num_channels),
        d_model=int(getattr(args, "a0_d_model", 64)),
        d_ff=int(getattr(args, "a0_d_ff", 128)),
        n_heads=int(getattr(args, "a0_n_heads", 4)),
        e_layers=int(getattr(args, "a0_e_layers", 1)),
        dropout=float(getattr(args, "a0_dropout", 0.1)),
        freq=getattr(args, "freq", "d" if args.pred_len == 30 else "h"),
        task_name="long_term_forecast",
        exog_enabled=exog_enabled,
        exog_gate_init=0.0,
        individual=False,
        moving_avg=25,
    )
    return SimpleNamespace(**config)


def _forecast_batch(model, batch, horizon, device):
    x, y, x_mark, _ = batch
    history = x.to(device=device, dtype=torch.float32, non_blocking=True)
    target = y[:, -horizon:].to(device=device, dtype=torch.float32, non_blocking=True)
    marks = None
    if model.exog_enabled:
        marks = x_mark.to(device=device, dtype=torch.float32, non_blocking=True)
    return model(history, marks), target


@torch.no_grad()
def _validation_score(model, loader, horizon, device, mean, scale):
    """Raw-scale normalized MAE, the ProbTS quantile score for a point mass."""
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    windows = 0
    for batch in loader:
        prediction, target = _forecast_batch(model, batch, horizon, device)
        abs_error = ((prediction.double() - target).abs() * scale).sum((1, 2))
        target_mass = (target.double() * scale + mean).abs().sum((1, 2))
        total += (abs_error / target_mass.clamp_min(1e-8)).sum()
        windows += len(target)
    result = float(total) / windows
    if not np.isfinite(result):
        raise ValueError("validation normalized MAE needs finite predictions and targets")
    return result


def fit_a0(args, data, output_directory, device):
    """Train on the supplied point-fit Dataset and return the best frozen model."""
    train = data["train"]
    val = data["val"]
    if not len(train) or not len(val):
        raise ValueError("A0 requires nonempty point-fit TRAIN and inner validation sets")
    mean = np.asarray(data["metric_mean"], dtype="<f8")
    scale = np.asarray(data["metric_scale"], dtype="<f8")
    if (mean.ndim != 1 or not mean.size or mean.shape != scale.shape or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("metric_mean and metric_scale must be finite channel vectors with positive scale")
    model_args = a0_args(args, len(mean))
    configured_lr = getattr(args, "a0_lr", None)
    lr = 1e-4 if configured_lr is None else float(configured_lr)
    epochs = int(getattr(args, "a0_epochs", 50))
    batch_size = int(getattr(args, "a0_batch_size", 16))
    batches_per_epoch = int(getattr(args, "a0_batches_per_epoch", 100))
    patience = int(getattr(args, "a0_patience", 10))
    workers = int(getattr(args, "num_workers", 0))
    if not np.isfinite(lr) or lr <= 0 or min(epochs, batch_size, batches_per_epoch, patience) <= 0 or workers < 0:
        raise ValueError("invalid A0 optimizer or loader settings")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pth"
    summary_file = output / "selection.json"
    identity = {
        "model_config": vars(model_args),
        "learning_rate": lr,
        "max_epochs": epochs,
        "batch_size": batch_size,
        "batches_per_epoch": batches_per_epoch,
        "patience": patience,
        "point_train_windows": len(train),
        "inner_val_windows": len(val),
        "scaler_sha256": hashlib.sha256(mean.tobytes() + scale.tobytes()).hexdigest(),
        "data_protocol_sha256": data.get("protocol_sha256"),
    }
    device = torch.device(device)
    if checkpoint.is_file():
        if not getattr(args, "resume", False):
            raise FileExistsError(f"A0 checkpoint exists at {checkpoint}; use resume or a new run directory")
        payload = load_trusted_checkpoint(checkpoint)
        if payload.get("identity") != identity:
            raise ValueError(f"existing A0 checkpoint at {checkpoint} uses a different training protocol")
        model = A0Forecast(model_args)
        model.core.load_state_dict(payload["state_dict"])
        if not summary_file.is_file():
            summary_file.write_text(json.dumps(payload["selection"], indent=2) + "\n", encoding="utf-8")
        return model.to(device).eval().requires_grad_(False)
    if summary_file.exists():
        raise FileExistsError(f"A0 selection exists without its checkpoint at {output}")

    torch.manual_seed(model_args.seed)
    model = A0Forecast(model_args).to(device)
    generator = torch.Generator().manual_seed(model_args.seed)
    sampler = RandomSampler(
        train, replacement=True, num_samples=batch_size * batches_per_epoch, generator=generator
    )
    loader_options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train, sampler=sampler, **loader_options)
    val_loader = DataLoader(val, shuffle=False, **loader_options)
    mean = torch.as_tensor(mean, dtype=torch.float64, device=device)
    scale = torch.as_tensor(scale, dtype=torch.float64, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_score = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        batch_mse = torch.zeros((), device=device)
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction, target = _forecast_batch(model, batch, model_args.pred_len, device)
            loss = F.mse_loss(prediction, target)
            loss.backward()
            optimizer.step()
            batch_mse += loss.detach()
        val_score = _validation_score(model, val_loader, model_args.pred_len, device, mean, scale)
        history.append({
            "epoch": epoch,
            "train_mse": batch_mse.item() / batches_per_epoch,
            "val_crps": val_score,
        })
        if val_score < best_score:
            best_score, best_epoch = val_score, epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.core.state_dict().items()}
        if epoch - best_epoch >= patience:
            break

    model.core.load_state_dict(best_state)
    selection = {
        "checkpoint": checkpoint.name,
        "selection_data": "purged_inner_val",
        "selection_metric": "deterministic_ProbTS_CRPS_raw_scale_normalized_MAE",
        "optimizer": "Adam",
        "training_objective": "scaled_mse",
        "best_epoch": best_epoch,
        "val_crps": best_score,
        "epochs_run": len(history),
        "identity": identity,
        "history": history,
    }
    payload = {
        "format": "fpem_k2vae_short_a0_v1",
        "model_config": vars(model_args),
        "state_dict": best_state,
        "identity": identity,
        "selection": selection,
    }
    checkpoint_tmp = output / ".checkpoint.pth.tmp"
    torch.save(payload, checkpoint_tmp)
    checkpoint_tmp.replace(checkpoint)
    summary_tmp = output / ".selection.json.tmp"
    summary_tmp.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    summary_tmp.replace(summary_file)
    return model.eval().requires_grad_(False)
