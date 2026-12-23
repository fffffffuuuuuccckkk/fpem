"""Measure history information about signed A0 bias on untouched TSLib TEST."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tools.fpem_history_bias_statistics import (
    SPLITS, TimeBlocks, compare_models, conditional_analysis, designs, feature_design,
    fit_probes, permutation_importance, quantile_analysis, score_models,
)


VARIANT = "HistoryBiasProbe"
SCHEMA = 1


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 ** 2), b""):
            hasher.update(part)
    return hasher.hexdigest()


def save_json(path, result):
    def encode(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=encode) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def slope(x):
    points = np.linspace(-.5, .5, x.shape[1])
    return np.einsum("t,btc->bc", points, x) / (points @ points) if len(points) > 1 else np.zeros(x.shape[::2])


def history_stats(x, seasonal_lag):
    quarter = max(1, x.shape[1] // 4)
    early, late = x[:, :quarter], x[:, -quarter:]
    diff = np.diff(x, axis=1)
    centered = x - x.mean(1, keepdims=True)
    spectrum = np.square(abs(np.fft.rfft(centered, axis=1)))[:, 1:]
    energy = spectrum.sum(1)
    peak = spectrum.argmax(1)
    fraction = np.take_along_axis(spectrum, peak[:, None], 1).squeeze(1) / np.maximum(energy, 1e-12)

    def autocorr(lag):
        a, b = centered[:, lag:], centered[:, :-lag]
        return (a * b).sum(1) / np.maximum(np.sqrt(np.square(a).sum(1) * np.square(b).sum(1)), 1e-12)

    values = {
        "level": x.mean(1), "last": x[:, -1], "scale": x.std(1), "slope": slope(x),
        "recent_slope": slope(late), "mean_shift": late.mean(1) - early.mean(1),
        "diff_signed": diff.mean(1), "diff_abs": abs(diff).mean(1), "diff_scale": diff.std(1),
        "volatility_shift": late.std(1) - early.std(1), "lag1_corr": autocorr(1),
        "spectral_peak_fraction": fraction, "spectral_peak_cycles": np.where(energy > 1e-12, peak + 1, 0),
    }
    if 1 < seasonal_lag < x.shape[1]:
        values["seasonal_corr"] = autocorr(seasonal_lag)
    return (np.column_stack([v for matrix in values.values() for v in (matrix.mean(1), matrix.std(1))]),
            [f"history_{name}_{pool}" for name in values for pool in ("mean", "channel_std")])


def sequence_features(x, prefix):
    # Keep channel identity and use only fixed, data-independent pooling.
    pieces = [x.mean(1), x.std(1), slope(x), x[:, -1]]
    parts = np.array_split(x, min(x.shape[1], 8), axis=1)
    pieces.extend(part.mean(1) for part in parts)
    features = np.column_stack(pieces)
    names = [f"{prefix}_{part}_c{i}" for part in ("mean", "std", "slope", "last",
             *(f"bin{j + 1}" for j in range(len(parts)))) for i in range(x.shape[2])]
    return features, names


def calendar_features(last_seen, origin):
    minute = last_seen.hour.to_numpy() * 60 + last_seen.minute.to_numpy()
    periods = {"day": minute / 1440, "week": (last_seen.weekday.to_numpy() + minute / 1440) / 7,
               "year": (last_seen.dayofyear.to_numpy() - 1) / 366}
    return (np.column_stack((origin, *[part for p in periods.values()
             for part in (np.sin(2 * np.pi * p), np.cos(2 * np.pi * p))])),
             ["origin_index", *[f"{name}_{trig}" for name in periods for trig in ("sin", "cos")]])


def forecast_and_hidden(model, history, marks):
    import torch

    if model.backbone == "dlinear":
        seasonal, trend = model.core.decompsition(history)
        components = []
        for component in (seasonal, trend):
            pooled = torch.nn.functional.adaptive_avg_pool1d(component.transpose(1, 2), min(history.shape[1], 16))
            components.extend([pooled.mean(1), pooled.std(1, unbiased=False)])
        return model(history, marks), torch.cat(components, dim=-1)
    hidden, shift, scale = model.core.encode(history, exog=marks if model.exog_enabled else None)
    prediction = model.core.forecast_head(hidden).transpose(1, 2) * scale + shift
    if model.exog_enabled:
        hidden, _, _ = model.core.encode(history)
    return prediction, torch.cat((hidden.mean((1, 2)), hidden.std((1, 2), unbiased=False)), dim=1)


def split_ids(size, split, ranges, stride):
    low, high = ranges.get(split, (0, size))
    if not 0 <= low < high <= size or (high - low + stride - 1) // stride < 4:
        raise ValueError(f"Invalid or too short {split} slice {(low, high)} of {size} windows")
    return np.arange(low, high, stride, dtype=np.int64)


def normalized_residual(prediction, target, train_std, loader_standardized):
    residual = target - prediction
    return residual if loader_standardized else residual / train_std[None, None, :]


def extract_split(model, args, opts, split, timestamps, reference_scale, channel_names, out):
    import torch
    from torch.utils.data import DataLoader, Subset
    from models.predictive_env.identity_tensor_eiil import identity_tensor_gradient
    from models.predictive_env.periodic_exog import _split_bounds
    from tools.fpem_tslib_data import datasets_and_loaders

    base, data, _ = datasets_and_loaders(args, split)
    ids = split_ids(len(base), split, opts.ranges, opts.stride)
    start, end = _split_bounds(opts.dataset, split, len(timestamps), args.seq_len)
    if len(base.data_x) != end - start or ids[-1] + args.seq_len + args.pred_len > end - start:
        raise ValueError("TSLib calendar, forecast windows and split boundaries disagree")
    origin = start + ids + args.seq_len
    step = timestamps.to_series().diff().median()
    date_steps = timestamps[origin[0]:origin[-1] + args.pred_len].to_series().diff().iloc[1:]
    names = {
        "window_first_index": int(start + ids[0]), "window_last_index": int(origin[-1] + args.pred_len - 1),
        "first_forecast": timestamps[origin[0]].isoformat(),
        "last_forecast": timestamps[origin[-1] + args.pred_len - 1].isoformat(),
        "n_windows": len(ids), "tslib_windows": len(base), "loader_standardized": bool(base.scale),
        "duplicate_target_timestamp_steps": int((date_steps == pd.Timedelta(0)).sum()),
        "target_timestamp_gaps": int((date_steps > step).sum()),
    }
    cache_npz = out / f"windows_{split}.npz"
    grad_path = out / f"calibration_gradient_{split}.npy"
    metadata = out / f"features_{split}.json"
    if cache_npz.is_file() and grad_path.is_file() and metadata.is_file():
        print(f"Reusing verified extraction {split} with {len(ids)} windows", flush=True)
        with np.load(cache_npz) as handle:
            arrays = {key: handle[key] for key in handle.files}
        gradients = np.load(grad_path, mmap_mode="r")
        if not np.array_equal(arrays["origin"], origin) or gradients.shape != (len(ids), args.pred_len, args.enc_in):
            raise ValueError("Cached split does not match sample IDs or gradient shape")
        return arrays, gradients, json.loads(metadata.read_text(encoding="utf-8")), names
    scale = np.asarray(base.scaler.scale_ if base.scale else reference_scale, dtype=np.float64)
    if not np.allclose(scale, reference_scale, rtol=1e-12, atol=0.) or (scale <= 0).any():
        raise ValueError("Expected the same positive TRAIN scaler for all splits")
    lender = DataLoader(Subset(data, ids.tolist()), batch_size=args.batch_size, shuffle=False,
                        drop_last=False, num_workers=args.num_workers)
    print(f"Extracting {split}: {len(ids)} windows, {args.pred_len} steps, {len(channel_names)} channels", flush=True)
    tempgrad = grad_path.with_name(grad_path.stem + ".partial.npy")
    arrays = {}
    columns = {}
    cursor = 0
    with tempgrad.open("wb", buffering=0) as stream, torch.inference_mode():
        np.lib.format.write_array_header_2_0(stream, {"descr": np.dtype(np.float64).str,
            "fortran_order": False, "shape": (len(ids), args.pred_len, args.enc_in)})
        for x, y, marks, _ in lender:
            x = x.float().to(opts.device)
            marks = marks.float().to(opts.device)
            yh, hidden = forecast_and_hidden(model, x, marks)
            end_batch = cursor + len(x)
            y = y[:, -args.pred_len:].float()
            if yh.shape != y.shape or not torch.isfinite(yh).all():
                raise ValueError("A0 forecast does not match finite [B,H,C] TSLib targets")
            if cursor == 0:
                official = model(x, marks)
                torch.testing.assert_close(yh, official, atol=1e-7, rtol=1e-6)
            xp, yp, target = x.cpu().numpy(), yh.cpu().numpy().astype(np.float64), y.numpy().astype(np.float64)
            stats, columns["stats"] = history_stats(xp, opts.seasonal_lag)
            pred_features, columns["output"] = sequence_features(yp, "forecast")
            if model.exog_enabled:
                exog, columns["exog"] = sequence_features(marks.cpu().numpy(), "calendar_token")
            else:
                exog, columns["exog"] = np.empty((len(x), 0)), []
            residual = normalized_residual(yp, target, scale, base.scale)
            g = identity_tensor_gradient(yh, y).numpy()
            g.tofile(stream)
            scalar = g.sum((1, 2))
            # Exact scalar-probe check against the same A0/target scale.
            expected_scalar = 2 * (yp * (yp - target)).mean((1, 2))
            np.testing.assert_allclose(scalar, expected_scalar, atol=1e-11, rtol=1e-9)
            b = residual.mean((1, 2))
            latent = hidden.cpu().numpy()
            columns["hidden"] = [f"history_encoder_{j}" for j in range(latent.shape[1])]
            tensors = {
                "stats": stats, "output": pred_features, "exog": exog, "hidden": latent,
                "bias": b, "bias_abs": abs(b), "bias_channel": residual.mean(1), "bias_horizon": residual.mean(2),
                "forecast_level": yp.mean((1, 2)), "target_level": target.mean((1, 2)),
                "mse_standardized": np.square(residual).mean((1, 2)),
                "gradient_mean": g.mean((1, 2)), "gradient_scalar": scalar, "gradient_direction": np.sign(scalar),
                "gradient_norm": np.sqrt(np.square(g).sum((1, 2))),
                "gradient_positive": (g > 0).mean((1, 2)), "gradient_negative": (g < 0).mean((1, 2)),
                "gradient_zero": (g == 0).mean((1, 2)),
            }
            for name, tensor in tensors.items():
                if name not in arrays:
                    dtype = np.float32 if name in ("stats", "output", "exog", "hidden") else np.float64
                    arrays[name] = np.empty((len(ids), *tensor.shape[1:]), dtype=dtype)
                arrays[name][cursor:end_batch] = tensor
            cursor = end_batch
    if cursor != len(ids):
        raise ValueError("TSLib extraction dropped or reordered windows")
    os.replace(tempgrad, grad_path)
    time, columns["time"] = calendar_features(timestamps[origin - 1], origin)
    arrays.update(time=time.astype(np.float32), origin=origin, sample_id=ids,
                  origin_timestamp=timestamps[origin].to_numpy(dtype="datetime64[ns]").astype("int64"))
    tmp = cache_npz.with_name(cache_npz.stem + ".partial.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, cache_npz)
    save_json(metadata, columns)
    return arrays, np.load(grad_path, mmap_mode="r"), columns, names


def analyze(records, gradients, columns, metadata, opts, out):
    from tools.fpem_history_bias_gradients import coordinate_signs, gradient_probes
    from tools.fpem_history_bias_report import write_case

    print("Fitting TRAIN-only feature preprocessing", flush=True)
    features, labels, normalization = feature_design(records, columns, opts)
    save_json(out / "feature_preprocessing.json", normalization)
    groups, x = designs(features)
    ytrain, yval, ytest = [records[split]["bias"] for split in SPLITS]
    models, reg, cls, search = fit_probes(groups, x["train"], x["val"], ytrain, yval, opts)
    save_json(out / "validation_selection.json", {"regression": reg, "classification": cls, "inputs": groups})
    blocks = TimeBlocks(records["test"]["origin"], opts)
    intervals = [s for s in np.array_split(np.arange(len(ytest)), opts.time_blocks) if len(s)]
    predictions, metrics, time_scores, amplitudes = score_models(models, reg, cls, x, records, blocks, intervals, opts)
    comparisons = compare_models(predictions, reg, cls, ytest, blocks, opts)
    raw_labels = dict(labels, stats=columns["stats"])
    quantiles = quantile_analysis(records, features, raw_labels, blocks, intervals, opts)
    coefficients = conditional_analysis(features, labels, ytest, blocks, intervals, opts)
    importance = permutation_importance(models["All", "linear"], features, groups["All"], labels, ytest, blocks, opts)
    gm, gs, gpred, gpca = gradient_probes(x, gradients, opts)
    save_json(out / "gradient_pca.json", gpca)
    tables = {"metrics": metrics, "val_search": search, "time_metrics": time_scores,
              "amplitude_metrics": amplitudes, "paired_comparisons": comparisons, "feature_quantiles": quantiles,
              "conditional_coefficients": coefficients, "permutation_importance": importance,
              "gradient_metrics": gm, "gradient_val_search": gs, "gradient_coordinate_sign": coordinate_signs(gradients)}
    write_case(out, metadata, records, blocks, intervals, tables, predictions, reg, cls, gpred, opts)


def read_timestamps(path):
    date = pd.read_csv(path, usecols=["date"])["date"]
    values = pd.DatetimeIndex(pd.to_datetime(date, errors="raise"))
    if not values.is_monotonic_increasing or values.hasnans:
        raise ValueError("Expected nondecreasing CSV dates for ordered TSLib windows")
    return values


def run(opts):
    import torch
    from threadpoolctl import threadpool_limits
    from tools.fpem_tslib_data import datasets_and_loaders, load_a0
    from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry

    torch.set_num_threads(opts.threads)
    reg = ArtifactRegistry(opts.registry)
    key = ArtifactKey(opts.backbone, opts.dataset, opts.pred_len, opts.exog, opts.seed)
    a0 = reg.resolve_a0(key, run_id=opts.a0_run, sha256=opts.a0_sha256)
    cli = SimpleNamespace(**vars(opts), gpu=(opts.device.index or 0) if opts.device.type == "cuda" else -1,
        extract_batch_size=opts.batch_size, a0_config=None, num_workers=0, inverse=False, a0_epochs=None,
        a0_lr=None, patience=3, lradj="type1")
    model, args = load_a0(a0.checkpoint, a0.provenance, key, cli, opts.device)
    if args.seq_len < 2:
        raise ValueError("The history feature probe requires at least two observed steps")
    csv_path = Path(args.root_path) / args.data_path
    timestamps = read_timestamps(csv_path)
    train, _, _ = datasets_and_loaders(args, "train")
    native = np.asarray(train.data_x, dtype=np.float64)
    if train.scale:
        train_std, train_mean = np.asarray(train.scaler.scale_), np.asarray(train.scaler.mean_)
    else:
        std = native.std(0)
        train_std, train_mean = np.where(std > 0, std, 1.), native.mean(0)
    raw_names = [name for name in pd.read_csv(csv_path, nrows=0).columns if name != "date"]
    if getattr(args, "data", "") == "custom" and args.target in raw_names:
        raw_names = [name for name in raw_names if name != args.target] + [args.target]
    if len(raw_names) != args.enc_in:
        raise ValueError("Could not identify the TSLib output channels")
    out = reg.variant_dir(key, opts.run_id, VARIANT)
    out.mkdir(parents=True, exist_ok=True)
    sig = {"schema": SCHEMA, "checkpoint": str(a0.checkpoint), "a0_sha256": a0.sha256,
           "csv": str(csv_path), "csv_sha256": digest(csv_path), "seq_len": args.seq_len,
           "code": {name: digest(Path(__file__).with_name(name)) for name in (
               Path(__file__).name, "fpem_history_bias_statistics.py", "fpem_history_bias_gradients.py",
               "fpem_history_bias_report.py")},
           "settings": {k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(opts).items()},
           "dataset": key.dataset, "backbone": key.backbone, "horizon": key.horizon, "channels": raw_names,
           "exog": key.exog, "exog_source": args.periodic_mode if model.exog_enabled else None,
           "model_selection": "TRAIN fit and VAL model/hyperparameter/threshold selection",
           "scaling": {"train_mean": train_mean.tolist(), "train_std": train_std.tolist(),
                       "original_loader_standardized": bool(train.scale)},
           "native_cadence": str(timestamps.to_series().diff().median()), "source_split": "TSLib",
           "timestamp_alignment": {"duplicates_in_csv": int(timestamps.duplicated().sum()),
                                   "time_block_axis": "raw CSV row positions in unchanged TSLib order"}}
    previous = out / "config.json"
    if previous.is_file() and json.loads(previous.read_text(encoding="utf-8")) != sig:
        raise ValueError(f"Existing run has a different configuration or code version: {out}")
    if (out / "complete.json").is_file():
        print(f"COMPLETE (already verified) {out}", flush=True)
        return
    save_json(previous, sig)
    records, gradients, split_meta = {}, {}, {}
    with threadpool_limits(limits=opts.threads):
        for split in SPLITS:
            records[split], gradients[split], names, split_meta[split] = extract_split(
                model, args, opts, split, timestamps, train_std, raw_names, out)
            if split == "train":
                columns = names
            elif names != columns:
                raise ValueError("History feature schema changed across TSLib splits")
        if any(split_meta[left]["window_last_index"] >= records[right]["origin"][0]
               for left, right in (("train", "val"), ("val", "test"))):
            raise ValueError("Future target windows overlap across TSLib splits")
        analyze(records, gradients, columns, dict(sig, splits=split_meta), opts, out)
    save_json(out / "complete.json", {"a0_sha256": a0.sha256, "sample_counts": {
        split: len(records[split]["bias"]) for split in SPLITS}, "report": "report.md"})
    print(f"COMPLETE {out}", flush=True)


def parse_args(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--root-path", type=Path)
    parser.add_argument("--data-path")
    parser.add_argument("--backbone", required=True, choices=("patchtst", "itransformer", "dlinear", "moderntcn"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pred-len", type=int, required=True)
    parser.add_argument("--exog", choices=("on", "off"), default="off")
    parser.add_argument("--a0-run", required=True)
    parser.add_argument("--a0-sha256", required=True)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--periodic-mode", choices=("day", "week", "both", "timeF"), default="both")
    parser.add_argument("--ranges", type=json.loads, default={},
                        help="Optional half-open per-split ranges of original TSLib window IDs as JSON")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--block-length", type=int, required=True, help="Block length in raw time steps")
    parser.add_argument("--time-blocks", type=int, default=3)
    parser.add_argument("--min-blocks", type=int, default=8)
    parser.add_argument("--neutral", type=float, default=.02)
    parser.add_argument("--seasonal-lag", type=int, default=0)
    parser.add_argument("--deep-quantiles", type=int, default=4)
    parser.add_argument("--quantile-bins", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=299)
    parser.add_argument("--permutations", type=int, default=299)
    parser.add_argument("--importance-repeats", type=int, default=12)
    parser.add_argument("--ridge-alphas", nargs="+", type=float, default=[.1, 10., 1000.])
    parser.add_argument("--mlp-alphas", nargs="+", type=float, default=[.0001, .01])
    parser.add_argument("--mlp-width", type=int, default=32)
    parser.add_argument("--mlp-epochs", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--output-dim", type=int, default=24)
    parser.add_argument("--gradient-rank", type=int, default=12)
    parser.add_argument("--gradient-pca-rows", type=int, default=2048, help="0 uses all TRAIN rows for PCA")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    opts = parser.parse_args(argv)
    positive = (opts.pred_len, opts.stride, opts.block_length, opts.min_blocks, opts.time_blocks, opts.bootstrap,
                opts.permutations, opts.importance_repeats, opts.mlp_epochs, opts.threads, opts.batch_size,
                opts.deep_quantiles, opts.quantile_bins, opts.hidden_dim, opts.output_dim, opts.gradient_rank,
                opts.mlp_width)
    if min(positive) < 1 or opts.block_length < opts.stride or opts.gradient_pca_rows < 0 or opts.neutral < 0:
        parser.error("Expected positive budgets and a nonnegative neutral threshold")
    if min(opts.ridge_alphas + opts.mlp_alphas) <= 0 or not set(opts.ranges).issubset(SPLITS):
        parser.error("Expected positive regularization and known TSLib split range keys")
    return opts


if __name__ == "__main__":
    run(parse_args())
