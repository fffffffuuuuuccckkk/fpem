"""Train and replay shared predictive factors within the ordered FPEM workflow."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models.predictive_env.entropy_weighted_r3 import validate_environment_probabilities
from models.predictive_env.environment_guided import full_train_risk
from models.predictive_env.predictive_factors import (
    FactorCorrection, PredictiveFactorProjector, weighted_response_eigenbasis,
)
from tools.fpem_ablation_stages import _device, dump


def factor_features(record, channels, ids):
    """Pool frozen history encodings with per-variable history statistics and marks."""
    history = record.get("factor_history")
    n = len(record["key"]) // channels
    if history is None or history.ndim != 2 or len(history) != n:
        raise ValueError("predictive factors need an aligned frozen history representation")
    keys = record["key"].reshape(n, channels, 64)[ids]
    shift = record["shift"].reshape(n, channels)[ids]
    ratio = record["ratio"].reshape(n, channels)[ids]
    fields = [history[ids], shift, ratio, keys[..., -1], keys[..., -8:].mean(2),
              np.abs(np.diff(keys, axis=2)).mean(2)]
    if "history_exog" in record:
        marks = record["history_exog"]
        if marks.ndim != 2 or len(marks) != n:
            raise ValueError("historical exogenous factors must match the window order")
        fields.append(marks[ids])
    features = np.ascontiguousarray(np.column_stack(fields), dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("nonfinite predictive factor history inputs")
    return features


def factor_history_features(model, history, marks, shift, scale, encoded_summary):
    """Build the same projector design directly from a frozen encoder batch."""
    from models.predictive_env.environment_guided import history_exog_summary
    from tools.run_fpem_dppm_g1_r3_full import history_key

    batch, _, channels = history.shape
    if encoded_summary.ndim != 2 or len(encoded_summary) != batch:
        raise ValueError("predictive factors need an aligned frozen history representation")
    key = history_key(history, 64)
    features = [encoded_summary, shift.reshape(batch, channels), scale.reshape(batch, channels),
                key[..., -1], key[..., -8:].mean(dim=2), key.diff(dim=2).abs().mean(dim=2)]
    if model.exog_enabled:
        if marks is None:
            raise ValueError("predictive factors require known historical exogenous marks")
        features.append(history_exog_summary(marks))
    result = torch.cat(features, dim=1).float()
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite predictive factor history inputs")
    return result


def forecast_responses(record, channels, ids):
    """Per-coordinate contributions to the current scalar EIIL probe gradient."""
    n, horizon = len(record["a0"]) // channels, record["a0"].shape[1]
    shift = record["shift"].reshape(n, channels, 1)[ids]

    def read(native, centered):
        if native in record:
            return record[native].reshape(n, channels, horizon)[ids]
        return record[centered].reshape(n, channels, horizon)[ids] + shift

    baseline = read("a0_native", "a0")
    target = read("truth_native", "y")
    response = (2. / (horizon * channels)) * baseline * (baseline - target)
    return response.transpose(0, 2, 1).reshape(len(response), horizon * channels)


def _standardizer(record, channels, n):
    total = total_sq = None
    for start in range(0, n, 128):
        features = factor_features(record, channels, slice(start,start+128)).astype(np.float64)
        mean_sum = features.sum(0)
        sq_sum = (features * features).sum(0)
        total = mean_sum if total is None else total + mean_sum
        total_sq = sq_sum if total_sq is None else total_sq + sq_sum
    mean = total / n
    scale = np.sqrt((total_sq / n - mean**2).clip(0.))
    scale[scale < 1e-6] = 1.
    return torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(scale.astype(np.float32))


def load_factor_projector(checkpoint, device):
    projector = PredictiveFactorProjector(**checkpoint["config"]).to(device)
    projector.load_state_dict(checkpoint["state_dict"])
    return projector.eval().requires_grad_(False)


def _features_tensor(record, channels, ids, mean, scale):
    features = torch.from_numpy(factor_features(record, channels, ids)).to(mean.device)
    if features.shape[1] != len(mean):
        raise ValueError("inference history representation/exogenous dimensions differ from TRAIN")
    return (features - mean) / scale


@torch.no_grad()
def predict_factors(checkpoint, record, channels, device, *, projector=None):
    """Replay a previously fitted projector without reading forecasts, truths or q."""
    n = len(record["key"]) // channels
    if not n or checkpoint["channels"] != channels:
        raise ValueError("predictive factor replay needs the fitted channel order")
    projector = load_factor_projector(checkpoint,device) if projector is None else projector
    mean, scale = checkpoint["feature_mean"].to(device), checkpoint["feature_scale"].to(device)
    result = np.empty((n,checkpoint["config"]["num_factors"]), np.float32)
    for start in range(0,n,128):
        sl = slice(start,start+128)
        result[sl] = projector(_features_tensor(record,channels,sl,mean,scale)).cpu().numpy()
    return result


def fit_factor_projector(cli, train_record, val_record, teacher_q, channels, output):
    """Fit the gradient basis only on TRAIN and select the projector on VAL."""
    device = _device(cli)
    n, d = len(train_record["a0"]) // channels, train_record["a0"].shape[1] * channels
    if len(teacher_q) != n or not len(val_record["a0"]):
        raise ValueError("soft TRAIN environments and a nonempty validation split are required")
    m, epochs, lr = cli.num_factors, cli.factor_epochs, cli.factor_lr
    center, basis, eigenvalues = weighted_response_eigenbasis(
        lambda ids: forecast_responses(train_record,channels,ids), d, teacher_q, m, device=device, seed=cli.seed)
    mean, scale = _standardizer(train_record,channels,n)
    mean, scale = mean.to(device), scale.to(device)
    config = {"input_dim":mean.numel(), "num_factors":m}
    model = PredictiveFactorProjector(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    trace, best = [], None
    n_val = len(val_record["a0"]) // channels
    stride = min(128,max(1,2**20 // d))

    def target(record, ids):
        response = torch.from_numpy(forecast_responses(record,channels,ids)).to(device)
        return (response - center) @ basis

    # Persist coefficients only as an in-memory [N,M] training array.
    with torch.no_grad():
        c_train = torch.cat([target(train_record,slice(i,i+stride)).cpu() for i in range(0,n,stride)])
        c_val = torch.cat([target(val_record,slice(i,i+stride)).cpu() for i in range(0,n_val,stride)])
    for epoch in range(epochs+1):
        with torch.no_grad():
            total = 0.
            for start in range(0,n_val,128):
                ids = slice(start,start+128)
                prediction = model(_features_tensor(val_record,channels,ids,mean,scale))
                total += float((prediction-c_val[ids].to(device)).square().sum())
        score = total/(n_val*m)
        trace.append({"epoch":epoch,"val_factor_mse":score})
        if not np.isfinite(score):
            raise FloatingPointError("nonfinite validation factor loss")
        if best is None or score < best[0]:
            best = score, epoch, {name:tensor.detach().cpu().clone() for name,tensor in model.state_dict().items()}
        if epoch == epochs:
            break
        order = np.random.RandomState(cli.seed+epoch).permutation(n)
        for start in range(0,n,128):
            ids = order[start:start+128]
            prediction = model(_features_tensor(train_record,channels,ids,mean,scale))
            loss = (prediction-c_train[ids].to(device)).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    torch.save({"mean":center.cpu(),"basis":basis.cpu(),"eigenvalues":eigenvalues.cpu(),
                "axis_order":"horizon_then_channel"},output/"gradient_basis.pt")
    info = {"source":"TRAIN_environment_balanced_scalar_probe_coordinate_responses",
            "eigensolver":"exact" if d <= 512 else "randomized",
            "eigenvalues":eigenvalues.cpu().tolist(),"train_windows":n,"val_windows":n_val,
            "selected_epoch":best[1],"val_factor_mse":best[0],"lr":lr}
    dump(output/"selection.json",{**info,"trace":trace})
    history_exog = train_record.get("history_exog")
    return {"config":config,"channels":channels,"state_dict":best[2],"feature_mean":mean.cpu(),
            "feature_scale":scale.cpu(),"exog_dim":0 if history_exog is None else history_exog.shape[1]}, info


def fit_factor_correction(cli, records, teacher_q, anchor, activations, channels, output, *, fit_anchor=None):
    """Learn D from frozen history-derived scores and a frozen forecast residual."""
    from tools.fpem_identity_entropy_stages import _grid

    device = _device(cli)
    if cli.selection_split != "val":
        raise ValueError("predictive factor correction requires validation selection")
    train = records["A"]
    val = records["val"]
    q = validate_environment_probabilities(torch.as_tensor(teacher_q)).cpu()
    n, t = len(q), train["y"].shape[1]
    n_val = len(val["y"]) // channels
    if n*channels != len(train["y"]) or n_val*channels != len(val["y"]):
        raise ValueError("factor correction requires complete windows in order")
    a = torch.as_tensor(activations["A"],dtype=torch.float32).detach().cpu()
    a_val = torch.as_tensor(activations["val"],dtype=torch.float32).detach().cpu()
    if len(a) != n or a_val.shape != (n_val,a.shape[1]):
        raise ValueError("correction and extracted factors must have aligned rows")
    train_base = anchor["A"] if fit_anchor is None else fit_anchor
    mass = q.sum(0).to(device)
    stride = min(128,max(1,2**20 // (t*channels)))

    def residual(record, base, ids):
        left = record["y"].reshape(-1,channels,t)[ids]
        right = base.reshape(-1,channels,t)[ids]
        return torch.from_numpy((left-right).transpose(0,2,1)).to(device)

    trials, best = [], None
    for lr in _grid(cli.variation_lrs,positive=True):
        model = FactorCorrection(a.shape[1],t,channels).to(device)
        optimizer = torch.optim.Adam(model.parameters(),lr=lr)
        trace = []
        for epoch in range(cli.epochs+1):
            with torch.no_grad():
                error = 0.
                for start in range(0,n_val,stride):
                    ids = slice(start,start+stride)
                    prediction = model(a_val[ids].to(device))
                    error += float((prediction-residual(val,anchor["val"],ids)).square().sum())
                score = error/(n_val*t*channels)
            info = {"lr":lr,"epoch":epoch,"selection_mse":score,"selection_split":"val",
                    "r3_training":"shared_predictive_factors"}
            trace.append(info)
            if not np.isfinite(score):
                raise FloatingPointError("nonfinite factor correction selection loss")
            if best is None or score < best[0]:
                best = score, {"basis":model.basis.detach().cpu().clone()}, dict(info)
            if epoch == cli.epochs:
                break
            order = np.random.RandomState(cli.seed+epoch).permutation(n)
            for start in range(0,n,stride):
                ids = order[start:start+stride]
                prediction = model(a[ids].to(device))
                per_window = (prediction-residual(train,train_base,ids)).square().mean((1,2))
                loss = full_train_risk(per_window,q[ids].to(device),mass,n)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        trials.append(trace)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    dump(output/"search.json",{"selected":best[2],"trials":trials})
    return best[1], best[2]
