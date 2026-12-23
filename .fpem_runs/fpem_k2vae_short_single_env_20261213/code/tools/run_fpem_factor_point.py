"""Fit environment-guided variation on an immutable full-model F03 forecast."""
from __future__ import annotations

import argparse
import hashlib
from itertools import chain
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset


@torch.no_grad()
def response_subspace(scan, weights, width, rank, device, seed):
    """Stream the centered covariance sketch without retaining response rows."""
    search_width = min(width, rank + 16)
    stream = iter(scan())
    first = next(stream)
    mean = first.new_zeros(width, device=device)
    exact = width <= 512 or search_width == width
    if exact:
        probe = result = None
    else:
        rng = torch.Generator().manual_seed(seed)
        probe = torch.randn(width, search_width, generator=rng, dtype=first.dtype).to(device)
        result = torch.zeros_like(probe)
    cursor = 0
    for response in chain((first,), stream):
        end = cursor + len(response)
        w = weights[cursor:end].to(device=device, dtype=response.dtype)
        mean += w @ response
        if result is not None:
            result.addmm_(response.T, (response @ probe) * w[:, None])
        cursor = end
    if cursor != len(weights):
        raise ValueError("response rows differ from TRAIN soft environments")
    if exact:
        return mean, torch.eye(width, device=device, dtype=mean.dtype)
    result -= mean[:, None] * (mean @ probe)[None, :]
    return mean, torch.linalg.qr(result, mode="reduced").Q


@torch.no_grad()
def finish_subspace(projected, weights, Q, rank):
    """Refine the sketch by diagonalizing its weighted centered covariance."""
    projected64 = projected.double()
    mass = weights.to(device=projected64.device, dtype=projected64.dtype)
    covariance = projected64.T @ (projected64 * mass[:, None])
    values, vectors = torch.linalg.eigh(covariance)
    rotation = vectors[:, -rank:].flip(1).to(Q)
    basis = Q @ rotation
    pivot = basis.abs().argmax(dim=0)
    sign = basis[pivot, torch.arange(rank, device=basis.device)].sign()
    rotated = rotation * sign
    return basis * sign, projected @ rotated.to(projected), values[-rank:].flip(0).clamp_min(0.)


def correction_basis(gram, cross, ridge):
    diagonal = torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
    return torch.linalg.solve(gram + ridge * diagonal, cross.to(gram.dtype)).to(cross.dtype)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def open_case(cli, device, *, load_environment=True):
    from tools.fpem_full_model_f03 import load_full_f03
    from tools.fpem_tslib_data import load_a0, load_trusted_checkpoint
    from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry

    key = ArtifactKey(cli.backbone, cli.dataset, cli.pred_len, cli.exog, cli.seed)
    registry = ArtifactRegistry(cli.registry)
    a0 = registry.resolve_a0(key, run_id=cli.a0_run, sha256=cli.a0_sha256)
    source = registry.resolve_variant(key, cli.f03_run, "F03", sha256=cli.f03_sha256,
                                      a0_sha256=a0.sha256, require_ready=True)
    provenance = source.provenance
    if (provenance.get("f03_scope") != "full"
            or provenance.get("f03_objective") != "foil_risk_variance"
            or provenance.get("selection_protocol") != "VAL_SELECTED_TEST_REPORT_ONLY"):
        raise ValueError("factor continuation requires the VAL-selected full-model FOIL checkpoint")
    model, args = load_a0(a0.checkpoint, a0.provenance, key, cli, device)
    bundle = load_trusted_checkpoint(source.checkpoint)
    if bundle.get("A0_sha256") != a0.sha256 or bundle.get("f03_scope") != "full":
        raise ValueError("F03 payload and registry provenance disagree")
    f03 = load_full_f03(model, bundle["components"]["full_model"])
    if not load_environment:
        return a0, source, model, f03, args, None, None
    environment = Path(provenance["environment_artifact"])
    metadata = read_json(environment / "environment_meta.json")
    signature = metadata["identity"]["signature"]
    if signature["a0_sha256"] != a0.sha256:
        raise ValueError("TRAIN EIIL belongs to another A0")
    if signature["data_sha256"] != file_sha256(Path(args.root_path) / args.data_path):
        raise ValueError("dataset CSV does not match the frozen TRAIN EIIL")
    assignments = environment / "assignments_train.npz"
    if file_sha256(assignments) != provenance["teacher_sha256"]:
        raise ValueError("TRAIN EIIL soft assignments differ from F03 provenance")
    with np.load(assignments, allow_pickle=False) as data:
        ids = np.array(data["sample_id"], dtype=np.int64)
        q = torch.as_tensor(data["q"], dtype=torch.float64)
    if (q.ndim != 2 or len(q) != len(ids) or q.shape[1] < 2 or not torch.isfinite(q).all()
            or (q < 0).any() or not torch.allclose(q.sum(1), torch.ones(len(ids), dtype=q.dtype), atol=1e-5)
            or (q.sum(0) <= 0).any()):
        raise ValueError("invalid TRAIN EIIL probability rows or empty environment")
    if provenance["router_sha256"] != metadata["file_sha256"]["router.pt"]:
        raise ValueError("archived F03 and TRAIN EIIL Router provenance differ")
    return a0, source, model, f03, args, ids, q


def batches(dataset, ids, args, device):
    loader = DataLoader(Subset(dataset, ids.tolist()), batch_size=args.batch_size,
                        num_workers=args.num_workers, shuffle=False, drop_last=False)
    for x, y, marks, _ in loader:
        yield (x.to(device, dtype=torch.float32),
               marks.to(device, dtype=torch.float32),
               y[:, -args.pred_len:].to(device, dtype=torch.float32))


@torch.no_grad()
def a0_factor_inputs(model, x, marks):
    from torch.nn.functional import adaptive_avg_pool1d
    from tools.fpem_predictive_factors import factor_history_features

    if model.backbone == "dlinear":
        shift = x.mean(1, keepdim=True)
        scale = x.var(1, keepdim=True, unbiased=False).add(1e-5).sqrt()
        parts = model.core.decompsition(x)
        pooled = [adaptive_avg_pool1d(v.transpose(1, 2), 8) for v in parts]
        summary = torch.cat([v for p in pooled for v in (p.mean(1), p.std(1, unbiased=False))], dim=1)
        prediction = model(x, marks)
    else:
        hidden, shift, scale = model.core.encode(x, exog=marks if model.exog_enabled else None)
        summary = torch.stack((hidden.mean((1, 2)), hidden.std((1, 2), unbiased=False)), dim=1)
        summary = adaptive_avg_pool1d(summary, 16).flatten(1)
        prediction = model.core.forecast_head(hidden).transpose(1, 2) * scale + shift
    return prediction, factor_history_features(model, x, marks, shift, scale, summary)


def response(pred, y):
    return (pred * (pred - y)).flatten(1) * (2.0 / (y.shape[1] * y.shape[2]))


@torch.no_grad()
def project_split(model, data, ids, args, device, mean, directions):
    zs, cs = [], []
    for x, marks, y in batches(data, ids, args, device):
        pred, features = a0_factor_inputs(model, x, marks)
        zs.append(features.cpu())
        cs.append(((response(pred, y) - mean) @ directions).cpu())
    return torch.cat(zs), torch.cat(cs)


def fit_projector(train, val, cli, device):
    from models.predictive_env.predictive_factors import PredictiveFactorProjector

    z, target = train
    z_val, target_val = val
    mean = z.mean(0).to(device)
    scale = z.std(0, unbiased=False).to(device)
    scale = torch.where(scale >= 1e-6, scale, 1.)
    rms = target.square().mean().sqrt().clamp_min(1e-9).to(device)
    projector = PredictiveFactorProjector(z.shape[1], target.shape[1]).to(device)
    optimizer = torch.optim.Adam(projector.parameters(), lr=cli.factor_lr)
    random = torch.Generator().manual_seed(cli.seed)
    best = float("inf")
    best_epoch = 0
    trace = []
    for epoch in range(cli.factor_epochs + 1):
        with torch.no_grad():
            error = 0.
            for ids in torch.arange(len(z_val)).split(256):
                fitted = projector((z_val[ids].to(device)-mean)/scale)
                error += (fitted-target_val[ids].to(device)/rms).square().sum().item()
            loss = error / target_val.numel()
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite factor-projector VAL loss")
        trace.append(loss)
        if loss < best:
            best, best_epoch = loss, epoch
            state = {name: value.detach().clone() for name, value in projector.state_dict().items()}
        if epoch == cli.factor_epochs:
            break
        for ids in torch.randperm(len(z), generator=random).split(256):
            prediction = projector((z[ids].to(device)-mean)/scale)
            loss = (prediction-target[ids].to(device)/rms).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    projector.load_state_dict(state)
    projector.eval().requires_grad_(False)
    return projector, mean, scale, rms, {"epoch": best_epoch, "relative_mse_trace": trace}


@torch.no_grad()
def activate(projector, features, mean, scale, output_scale):
    return torch.cat([projector((chunk.to(mean.device)-mean)/scale).cpu()
                      for chunk in features.split(256)]) * output_scale.cpu()


@torch.no_grad()
def fit_correction(f03, train, ids, args, device, acts, weights, ridge):
    a = acts.to(device)
    w = weights.to(device=device, dtype=a.dtype)
    rms = (a.square().T @ w).sqrt().clamp_min(1e-12)
    a = a / rms
    weighted = a * w[:, None]
    gram = a.double().T @ weighted.double()
    cross = a.new_zeros((a.shape[1], args.pred_len*args.enc_in))
    cursor = 0
    for x, marks, target in batches(train, ids, args, device):
        end = cursor + len(x)
        cross.addmm_(weighted[cursor:end].T, (target-f03(x,marks)).flatten(1))
        cursor = end
    if cursor != len(ids):
        raise ValueError("F03 TRAIN residual rows are misaligned")
    return (correction_basis(gram, cross, ridge)/rms[:, None]).reshape(-1,args.pred_len,args.enc_in)


@torch.no_grad()
def validation_alpha(f03, val, ids, args, device, acts, basis):
    error_delta, delta_squared = 0., 0.
    cursor = 0
    for x, marks, target in batches(val, ids, args, device):
        end = cursor + len(x)
        delta = (acts[cursor:end].to(device) @ basis.flatten(1)).reshape_as(target)
        error = f03(x, marks) - target
        error_delta += (error * delta).sum(dtype=torch.float64).item()
        delta_squared += delta.square().sum(dtype=torch.float64).item()
        cursor = end
    return float(np.clip(-error_delta / max(delta_squared, 1e-20), 0., 1.))


@torch.no_grad()
def evaluate(f03, data, ids, args, device, basis, alpha, acts=None, history_model=None, encoder=None):
    from utils.fpem_evaluation import ForecastMetricAccumulator, prepare_forecast_batch

    metrics = {name: ForecastMetricAccumulator() for name in ("F03", "F03+Factor", "F03+Factor_unscaled")}
    cursor = 0
    for x, marks, target in batches(data, ids, args, device):
        end = cursor + len(x)
        if acts is None:
            _, features = a0_factor_inputs(history_model, x, marks)
            projector, mean, scale, output_scale = encoder
            active = projector((features-mean)/scale)*output_scale
        else:
            active = acts[cursor:end].to(device)
        point = f03(x, marks)
        delta = (active @ basis.flatten(1)).reshape_as(point)
        for name, pred in zip(metrics, (point, point+alpha*delta, point+delta)):
            pred, y, _ = prepare_forecast_batch(pred.cpu().numpy(), target.cpu().numpy(), data,
                pred_len=args.pred_len, features=args.features, inverse=False)
            metrics[name].update(pred, y)
        cursor = end
    if cursor != len(ids):
        raise ValueError("evaluation did not cover all forecast windows")
    return {name: {**{k: float(value[k]) for k in ("mae", "mse")}, "rows": cursor}
            for name, metric in metrics.items() for value in [metric.result()]}


def main(cli):
    from tools.fpem_tslib_data import datasets_and_loaders

    output = Path(cli.output)
    if (output/"complete.json").is_file():
        marker = read_json(output/"complete.json")
        if (marker["f03_sha256"] == cli.f03_sha256
                and marker["metrics_sha256"] == file_sha256(output/"metrics.json")
                and marker["checkpoint_sha256"] == file_sha256(output/"checkpoint.pt")):
            print(f"Factor correction already complete: {output}", flush=True)
            return
        raise ValueError(f"existing complete output differs from requested F03: {output}")
    device = torch.device("cpu" if cli.gpu < 0 else f"cuda:{cli.gpu}")
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    a0, source, history, f03, args, ids, q = open_case(cli, device)
    train_base, train, _ = datasets_and_loaders(args, "train")
    val_base, val, _ = datasets_and_loaders(args, "val")
    val_ids = np.arange(len(val_base))
    if not np.array_equal(ids, np.arange(len(train_base))) or min(len(ids), len(val_ids)) < 2:
        raise ValueError("expected exact full TRAIN IDs from the archived environment and nonempty VAL")
    weights = (q/q.sum(0)).mean(1)
    width = args.pred_len * args.enc_in
    rank = min(cli.num_factors, width, len(train_base) - 1)
    print(f"TRAIN gradient sketch: {len(ids)} windows, response width {width}, rank {rank}", flush=True)

    def scan():
        with torch.no_grad():
            for x, marks, y in batches(train, ids, args, device):
                yield response(history(x, marks), y)

    gradient_mean, subspace = response_subspace(scan, weights, width, rank, device, cli.seed)
    print("TRAIN/VAL projection and history-only factor fitting", flush=True)
    z_train, projected = project_split(history, train, ids, args, device, gradient_mean, subspace)
    factor_basis, c_train, eigenvalues = finish_subspace(projected, weights, subspace, rank)
    del projected, subspace
    z_val, c_val = project_split(history, val, val_ids, args, device, gradient_mean, factor_basis)
    encoder = fit_projector((z_train,c_train), (z_val,c_val), cli, device)
    *encoder, fit = encoder
    a_train, a_val = [activate(encoder[0], z, *encoder[1:]) for z in (z_train,z_val)]
    del z_train, z_val, c_train, c_val
    print(f"Fitting variation to detached F03 residuals (factor epoch {fit['epoch']})", flush=True)
    basis = fit_correction(f03, train, ids, args, device, a_train, weights, cli.ridge)
    alpha = validation_alpha(f03, val, val_ids, args, device, a_val, basis)
    validation = evaluate(f03, val, val_ids, args, device, basis, alpha, acts=a_val)
    # Audit the replay before evaluating any TEST targets.
    archived = read_json(source.checkpoint.parent/"metrics.json")
    expected_val = archived["val"]
    if (expected_val["rows"] != validation["F03"]["rows"]
            or not np.isclose(expected_val["mse"], validation["F03"]["mse"], rtol=5e-4, atol=2e-6)):
        raise ValueError(f"F03 VAL does not reproduce archive: {validation['F03']} vs {expected_val}")
    print(f"VAL alpha={alpha:.6g}; evaluating stride-1 TEST", flush=True)
    test_base, test, _ = datasets_and_loaders(args, "test")
    scores = evaluate(f03, test, np.arange(len(test_base)), args, device, basis, alpha,
                      history_model=history, encoder=encoder)
    if (archived["test"]["rows"] != scores["F03"]["rows"]
            or not np.isclose(archived["test"]["mse"], scores["F03"]["mse"], rtol=5e-4, atol=2e-6)):
        raise ValueError(f"F03 TEST does not reproduce archive: {scores['F03']} vs {archived['test']}")
    output.mkdir(parents=True, exist_ok=True)
    projector, mean, scale, output_scale = encoder
    cpu = lambda x: x.detach().cpu()
    model_file = output/"checkpoint.pt"
    temp = output/f".checkpoint.{os.getpid()}.pt"
    torch.save({"format":"fpem_factor_point_v1", "factor_projector":projector.cpu().state_dict(),
                "feature_mean":cpu(mean),"feature_scale":cpu(scale),"score_scale":cpu(output_scale),
                "basis":cpu(basis),"horizon":args.pred_len,"channels":args.enc_in,"alpha":alpha,
                "gradient_basis":cpu(factor_basis),"gradient_mean":cpu(gradient_mean),
                "a0_checkpoint":str(a0.checkpoint),"a0_sha256":a0.sha256,
                "f03_checkpoint":str(source.checkpoint),"f03_sha256":source.sha256},temp)
    temp.replace(model_file)
    metrics = {"job": cli.job_id, "backbone":cli.backbone,"dataset":cli.dataset,"pred_len":cli.pred_len,
               "exog":cli.exog,"seed":cli.seed,"selection":"VAL_ONLY_TEST_REPORT_ONLY",
               "metric_space":"dataset_standardized","test_stride":1,"train_rows":len(ids),
               "frozen_f03_run":cli.f03_run,"f03_sha256":source.sha256,"a0_sha256":a0.sha256,
               "teacher_sha256":source.provenance["teacher_sha256"],
               "environment_artifact":source.provenance["environment_artifact"],
               "rank":rank,"factor_lr":cli.factor_lr,"factor_epochs":cli.factor_epochs,
               "factor_selection":fit,"selected_alpha":alpha,"ridge":cli.ridge,
               "gradient_eigenvalues":eigenvalues.tolist(),"val":validation,"test":scores,
               "peak_cuda_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None}
    write_json(output/"metrics.json", metrics)
    write_json(output/"complete.json", {"job":cli.job_id, "f03_sha256":source.sha256,
                                        "checkpoint_sha256":file_sha256(model_file),
                                        "metrics_sha256":file_sha256(output/"metrics.json")})
    print(f"Factor complete: {output}; TEST {scores['F03']['mse']:.6f} -> {scores['F03+Factor']['mse']:.6f}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry","dataset-root","dataset","backbone","exog","a0-run","a0-sha256",
                 "f03-run","f03-sha256","output","job-id"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--pred-len", required=True, type=int)
    p.add_argument("--seed", default=2021, type=int)
    p.add_argument("--gpu", default=0, type=int)
    p.add_argument("--batch-size", dest="extract_batch_size", default=8, type=int)
    p.add_argument("--num-workers", default=0, type=int)
    p.add_argument("--num-factors", default=4, type=int)
    p.add_argument("--factor-epochs", default=10, type=int)
    p.add_argument("--factor-lr", default=.001, type=float)
    p.add_argument("--ridge", default=1e-4, type=float)
    p.add_argument("--root-path")
    p.set_defaults(data_path=None, a0_config=None, a0_epochs=None, a0_lr=None,
                   inverse=False, patience=3, lradj="type1", periodic_mode="dataset")
    args = p.parse_args()
    if min(args.num_factors, args.factor_epochs, args.extract_batch_size, args.factor_lr, args.ridge) <= 0:
        p.error("factor dimensions, training settings, and batch size must be positive")
    return args


if __name__ == "__main__":
    main(parse_args())
