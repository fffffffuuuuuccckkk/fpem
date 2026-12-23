"""Stream TRAIN-only environment guidance on a frozen FOIL point predictor."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.predictive_env.environment_guided import (
    SharedVariationCorrection, history_exog_summary, variation_loss,
)
from tools.run_fpem_factor_point import batches, file_sha256, open_case, read_json, write_json


@torch.no_grad()
def guided_design(x, marks, point, use_exog):
    """Torch equivalent of the archived correction_design in native F03 replay."""
    from tools.run_fpem_dppm_g1_r3_full import history_key

    key = history_key(x, 64)
    centered = (point - x.mean(1, keepdim=True)).transpose(1, 2)
    recent = key[..., -16:]
    fields = [centered, key, key[..., -8:], recent.mean(-1, keepdim=True),
              recent.std(-1, unbiased=False, keepdim=True),
              (recent[..., -1:] - recent[..., :1]) / 15.]
    if use_exog:
        known = history_exog_summary(marks)
        fields.append(known[:, None].expand(-1, x.shape[2], -1))
    return torch.cat(fields, dim=-1)


def guided_forecast(f03, correction, x, marks, use_exog):
    """Inference requires only historical data and the frozen invariant forecast."""
    point = f03(x, marks)
    delta = correction(guided_design(x, marks, point, use_exog)).transpose(1, 2)
    return point, point + delta


def train_batches(dataset, ids, args, device, seed):
    index = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).numpy()
    windows = Subset(dataset, ids[index].tolist())
    loader = DataLoader(windows, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, drop_last=False)
    cursor = 0
    for x, y, marks, _ in loader:
        end = cursor + len(x)
        yield (x.to(device, dtype=torch.float32), marks.to(device, dtype=torch.float32),
               y[:, -args.pred_len:].to(device, dtype=torch.float32), index[cursor:end])
        cursor = end


@torch.no_grad()
def validation(f03, correction, dataset, ids, args, device):
    """Streaming VAL MSE in the same standardized TSLib coordinates."""
    errors = torch.zeros(2, device=device, dtype=torch.float64)
    count = rows = 0
    for x, marks, y in batches(dataset, ids, args, device):
        anchor, point = guided_forecast(f03, correction, x, marks, args.exog_enabled)
        errors[0] += (anchor-y).square().sum(dtype=torch.float64)
        errors[1] += (point-y).square().sum(dtype=torch.float64)
        count += y.numel()
        rows += len(y)
    if rows != len(ids) or not count:
        raise ValueError("VAL loader lost windows")
    answer = (errors/count).tolist()
    if not all(math.isfinite(value) for value in answer):
        raise FloatingPointError("nonfinite guided VAL forecast")
    return answer


@torch.no_grad()
def evaluate(f03, correction, dataset, ids, args, device):
    from utils.fpem_evaluation import ForecastMetricAccumulator, prepare_forecast_batch

    scores = {name: ForecastMetricAccumulator() for name in ("F03", "F03+GuidedR3")}
    rows = 0
    for x, marks, y in batches(dataset, ids, args, device):
        forecasts = guided_forecast(f03, correction, x, marks, args.exog_enabled)
        truth = y.cpu().numpy()
        for accumulator, point in zip(scores.values(), forecasts):
            pred, target, _ = prepare_forecast_batch(point.cpu().numpy(), truth, dataset,
                pred_len=args.pred_len, features=args.features, inverse=False)
            accumulator.update(pred, target)
        rows += len(y)
    if rows != len(ids):
        raise ValueError("evaluation did not cover all TSLib windows")
    return {name: {"mse": float(value["mse"]), "mae": float(value["mae"]), "rows": rows}
            for name, accumulator in scores.items() for value in [accumulator.result()]}


def train_guided(cli, f03, train, train_ids, q, val, val_ids, args, device):
    x, marks, _ = next(batches(train, train_ids[:1], args, device))
    with torch.no_grad():
        point = f03(x, marks)
        inputs = guided_design(x, marks, point, args.exog_enabled)
    exog_dim = 2 * marks.shape[-1] if args.exog_enabled else 0
    correction = SharedVariationCorrection(inputs.shape[-1], args.pred_len, exog_dim).to(device)
    optimizer = torch.optim.Adam(correction.parameters(), lr=cli.lr, weight_decay=1e-4)
    weights = q.to(device=device, dtype=torch.float32)
    mass = weights.sum(0)
    best, best_epoch, trace = math.inf, 0, []
    for epoch in range(cli.epochs + 1):
        correction.eval()
        anchor, score = validation(f03, correction, val, val_ids, args, device)
        trace.append({"epoch": epoch, "f03_val_mse": anchor, "val_mse": score})
        print(f"Guided R3 epoch={epoch} VAL MSE={score:.8g} (F03={anchor:.8g})", flush=True)
        if score < best - 1e-10:
            best, best_epoch = score, epoch
            state = {name: weight.detach().cpu().clone() for name, weight in correction.state_dict().items()}
        if epoch == cli.epochs or epoch-best_epoch >= cli.patience:
            break
        correction.train()
        train_count = 0
        loss_stats = torch.zeros(3, device=device, dtype=torch.float64)
        for x, marks, y, index in train_batches(train, train_ids, args, device, cli.seed+epoch):
            with torch.no_grad():
                anchor = f03(x, marks)
                design = guided_design(x, marks, anchor, args.exog_enabled)
            delta = correction(design).transpose(1, 2)
            loss, info = variation_loss(delta, y-anchor, weights[index], mass, len(q),
                balance=cli.env_balance, center=cli.env_center)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_stats += torch.stack(tuple(info.values())) * len(y)
            train_count += len(y)
        if train_count != len(train_ids):
            raise ValueError("TRAIN loader lost windows")
        mean_losses = (loss_stats/train_count).tolist()
        if not all(math.isfinite(value) for value in mean_losses):
            raise FloatingPointError("nonfinite training loss")
        trace[-1]["next_epoch_train"] = dict(zip(
            ("residual_mse", "environment_balanced_mse", "environment_center_mse"), mean_losses))
    correction.load_state_dict(state)
    return correction.eval().requires_grad_(False), best_epoch, trace


def main(cli):
    from tools.fpem_tslib_data import datasets_and_loaders

    output = Path(cli.output)
    if (output/"complete.json").is_file():
        marker = read_json(output/"complete.json")
        if (marker["job"] == cli.job_id and marker["f03_sha256"] == cli.f03_sha256
                and marker["metrics_sha256"] == file_sha256(output/"metrics.json")
                and marker["checkpoint_sha256"] == file_sha256(output/"checkpoint.pt")):
            print(f"Guided R3 already complete: {output}", flush=True)
            return
        raise ValueError(f"existing marked output differs from requested experiment: {output}")
    device = torch.device("cpu" if cli.gpu < 0 else f"cuda:{cli.gpu}")
    torch.manual_seed(cli.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    a0, source, a0_model, f03, args, train_ids, q = open_case(cli, device)
    del a0_model
    train_base, train, _ = datasets_and_loaders(args, "train")
    val_base, val, _ = datasets_and_loaders(args, "val")
    val_ids = np.arange(len(val_base))
    if not np.array_equal(train_ids, np.arange(len(train_base))) or not len(val_ids):
        raise ValueError("the archived TRAIN EIIL must align with the full TRAIN loader")
    print(f"Training-only EIIL weights: {len(train_ids)} windows, {q.shape[1]} environments", flush=True)
    head, epoch, trace = train_guided(cli, f03, train, train_ids, q, val, val_ids, args, device)
    del q
    archived = read_json(source.checkpoint.parent/"metrics.json")
    val_scores = evaluate(f03, head, val, val_ids, args, device)
    matches_baseline(archived["val"], val_scores["F03"], "VAL")
    test_base, test, _ = datasets_and_loaders(args, "test")
    test_scores = evaluate(f03, head, test, np.arange(len(test_base)), args, device)
    matches_baseline(archived["test"], test_scores["F03"], "TEST")
    output.mkdir(parents=True, exist_ok=True)
    model_file = output/"checkpoint.pt"
    temporary = output/f".checkpoint.{os.getpid()}.pt"
    torch.save({"format": "fpem_guided_point_v1", "head_config": head.config,
        "head_state_dict": head.cpu().state_dict(), "uses_test_environment": False,
        "a0_checkpoint": str(a0.checkpoint), "a0_sha256": a0.sha256,
        "f03_checkpoint": str(source.checkpoint), "f03_sha256": source.sha256}, temporary)
    temporary.replace(model_file)
    metrics = {"job": cli.job_id, "backbone": cli.backbone, "dataset": cli.dataset,
        "pred_len": cli.pred_len, "exog": cli.exog, "seed": cli.seed, "frozen_f03_run": cli.f03_run,
        "f03_sha256": source.sha256, "a0_sha256": a0.sha256,
        "environment_artifact": source.provenance["environment_artifact"],
        "teacher_sha256": source.provenance["teacher_sha256"],
        "r3_training": "environment_guided", "uses_test_environment": False,
        "selection": "VAL_ONLY_TEST_REPORT_ONLY", "metric_space": "dataset_standardized",
        "test_stride": 1, "train_rows": len(train_ids), "selected_epoch": epoch,
        "fallback_to_f03": epoch == 0, "lr": cli.lr, "epoch_budget": cli.epochs,
        "env_balance": cli.env_balance, "env_center": cli.env_center,
        "trace": trace, "val": val_scores, "test": test_scores,
        "peak_cuda_mib": torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None}
    write_json(output/"metrics.json", metrics)
    write_json(output/"complete.json", {"job": cli.job_id, "f03_sha256":source.sha256,
        "checkpoint_sha256":file_sha256(model_file), "metrics_sha256":file_sha256(output/"metrics.json")})
    print(f"Guided R3 complete: {output}; TEST MSE {test_scores['F03']['mse']:.6f} -> "
          f"{test_scores['F03+GuidedR3']['mse']:.6f}", flush=True)


def matches_baseline(expected, actual, split):
    if expected["rows"] != actual["rows"] or any(
        not np.isclose(expected[k], actual[k], rtol=5e-4, atol=2e-6) for k in ("mse", "mae")
    ):
        raise ValueError(f"F03 {split} does not reproduce archive: {actual} vs {expected}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset-root", "dataset", "backbone", "exog", "a0-run",
                 "a0-sha256", "f03-run", "f03-sha256", "output", "job-id"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--pred-len", required=True, type=int)
    parser.add_argument("--seed", default=2021, type=int)
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--batch-size", dest="extract_batch_size", default=8, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--root-path")
    parser.add_argument("--epochs", default=6, type=int)
    parser.add_argument("--patience", default=3, type=int)
    parser.add_argument("--lr", default=.001, type=float)
    parser.add_argument("--env-balance", default=.1, type=float)
    parser.add_argument("--env-center", default=.05, type=float)
    parser.set_defaults(data_path=None, a0_config=None, a0_epochs=None, a0_lr=None,
                        inverse=False, lradj="type1", periodic_mode="dataset")
    args = parser.parse_args()
    if (min(args.epochs, args.patience, args.extract_batch_size, args.lr) <= 0
            or min(args.env_balance, args.env_center) < 0):
        parser.error("invalid guided optimization settings")
    return args


if __name__ == "__main__":
    main(parse_args())
