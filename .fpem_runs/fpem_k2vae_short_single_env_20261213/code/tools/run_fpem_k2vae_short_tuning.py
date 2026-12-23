#!/usr/bin/env python3
"""Tune short-benchmark residual distributions from a completed frozen point run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.predictive_env.identity_tensor_eiil import load_history_router, route_history_router
from models.predictive_env.periodic_exog import periodic_features_from_dates
from tools import run_fpem_k2vae_short as benchmark
from tools import run_fpem_colab_short_probability as pipeline
from tools.fpem_flow_evaluation import ENVIRONMENT_FREE_SAMPLING, evaluate_crps_batches
from tools.fpem_k2vae_short_data import prepare_data
from tools.fpem_short_residual_calibration import ResidualScaleSearch
from tools.fpem_tslib_data import A0Forecast
from tools.run_fpem_soft_environment_flow import ArraySplit
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry


PROTOCOL = "k2vae_short_residual_tuning_v1"
MODE = "environment_guided"
ORIGINAL = "original"
TEMPORAL = "context_ou"
TIME_CORRELATION = .7
FIELDS = ("condition", "point", "invariant", "truth", "scale")
NONNEGATIVE = {"Solar", "Electricity", "Traffic"}


def history_context(series, starts, context):
    """Read level and local volatility directly from the same past windows."""
    history = series[starts[:, None] + np.arange(context)].transpose(0, 2, 1)
    mean = history.mean(-1)
    deviation = history.std(-1)
    quarter = context // 4
    change = history[:, :, -quarter:].mean(-1) - history[:, :, :quarter].mean(-1)
    stats = np.stack((mean, np.log1p(deviation), history[:, :, -1] - mean, change), -1)
    return np.clip(stats, -8., 8.), deviation, history


def residual_scale(fit_arrays, deviation):
    """Calculate scales using only residuals from the purged Flow training block."""
    residual = fit_arrays["truth"] - fit_arrays["point"]
    rms = np.sqrt(np.mean(np.square(residual), axis=(0, 1), dtype=np.float64))
    typical = np.median(deviation, axis=0)
    return np.clip(rms, .05, 5.).astype(np.float32), np.maximum(typical, .05)


def augment(arrays, profile, stats, deviation, history, parameters, patch_len):
    if profile == ORIGINAL:
        return arrays
    point = arrays["point"].transpose(0, 2, 1)
    patches = arrays["condition"].shape[2]
    pad = ((0, 0), (0, 0), (0, patches*patch_len - point.shape[-1]))
    trajectory = np.pad(point, pad, mode="edge").reshape(*point.shape[:2], patches, patch_len)
    past = np.pad(history, pad, mode="edge").reshape(*point.shape[:2], patches, patch_len)
    condition = np.concatenate((arrays["condition"], np.clip(trajectory, -8., 8.),
                                np.clip(past, -8., 8.),
                                np.broadcast_to(stats[:, :, None],
                                                (*point.shape[:2], patches, stats.shape[-1]))),
                               axis=-1).astype(np.float32, copy=False)
    result = {**arrays, "condition": condition}
    if profile == "scaled":
        rms, typical = parameters
        gain = np.sqrt(np.clip((deviation + .05)/(typical + .05), .25, 4.))
        result["scale"] = np.ascontiguousarray((gain*rms)[:, None], dtype=np.float32)
    return result


def solar_zero_hours(values, dates, train_end):
    """Discover channel-hours supported solely on zero using Solar TRAIN values."""
    hours = np.asarray(dates, dtype="datetime64[h]").astype(np.int64) % 24
    allow_zero = np.zeros((24, values.shape[-1]), dtype=bool)
    for hour in range(24):
        train = values[:train_end][hours[:train_end] == hour]
        if len(train) >= 14:
            allow_zero[hour] = np.all(train == 0, axis=0)
    return hours, allow_zero


def fit_calibration(model, arrays, settings, device, nonnegative, zero_mask):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(settings.seed + 601)
    search = ResidualScaleSearch(allow_nonnegative=nonnegative, allow_zero_mask=zero_mask is not None)
    with torch.no_grad():
        fields = FIELDS if zero_mask is None else (*FIELDS, "zero_mask")
        source = arrays if zero_mask is None else {**arrays, "zero_mask":zero_mask}
        for batch in ArraySplit("official_VAL", source, fields=fields).batches(
                settings.flow_batch_size, device):
            scale = batch["scale"] if settings.benchmark_residual_scale else torch.ones_like(batch["scale"])
            result = model.sample(batch["condition"], batch["point"], scale, 100, generator,
                                  chunk_size=settings.flow_chunk_size, steps=settings.flow_steps)
            mask = batch["zero_mask"].bool() if zero_mask is not None else None
            search.update(result["y_samples"], batch["truth"], settings.benchmark_decoder,
                          zero_mask=mask)
    return search.select(), search.report()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args):
    horizon = 30 if args.dataset == "ExchangeRate" else 24
    registry = ArtifactRegistry(args.registry)
    key = ArtifactKey(args.backbone, args.dataset, horizon, args.exog == "on", args.seed)
    source = registry.experiment_dir(key, args.source_id)
    out = registry.experiment_dir(key, args.run_id)
    if out == source or not (source/"complete").is_file():
        raise ValueError("tuning requires a complete source run and a distinct output run")
    protocol = read_json(source/"protocol.json")
    a0_run = protocol.get("environment_control", {}).get("source_run", args.source_id)
    a0_file = registry.a0_dir(key, a0_run)/"checkpoint.pth"
    point_file = source/"point_bundles.pt"
    original_flow = source/"F03+R3+Flow"/"flow"/MODE/"best.pt"
    base_report = read_json(source/"metrics.json")
    source_config = protocol["config"]
    a0_sha, point_sha, flow_sha = map(pipeline.sha256, (a0_file, point_file, original_flow))
    if (protocol["protocol"] != benchmark.PROTOCOL or base_report["A0_sha256"] != a0_sha or
            base_report["point_bundle_sha256"] != point_sha):
        raise ValueError("source point artifact differs from the completed benchmark")
    plan = dict(protocol=PROTOCOL, source_id=args.source_id, source_dir=str(source),
                A0_sha256=a0_sha, point_sha256=point_sha, source_flow_sha256=flow_sha,
                profiles=args.profiles, flow_epochs=args.flow_epochs, batch_budget=args.batches_per_epoch,
                flow_lrs=args.flow_lrs, selection="official VAL ProbTS_CRPS",
                n_paths=100, scope="same frozen F03+R3 point forecaster and split as source")
    if TEMPORAL in args.profiles:
        plan["time_correlation"] = TIME_CORRELATION
    protocol_path = out/"protocol.json"
    if protocol_path.is_file() and read_json(protocol_path) != plan:
        raise ValueError("tuning plan changed; use a different run ID")
    if (out/"complete").is_file() and (out/"metrics.json").is_file():
        print("REUSE", out, flush=True)
        return
    pipeline.write_json(protocol_path, plan)

    data = prepare_data(args.dataset, args.repo_root, args.cache_root)
    benchmark.check_contract(args.dataset, data)
    values = data["values"]
    if hashlib.sha256(values.tobytes()).hexdigest() != protocol["data_sha256"]:
        raise ValueError("the benchmark series changed since the point checkpoint was fitted")
    for split in ("VAL", "TEST"):
        if not np.array_equal(data[split.lower()+"_origins"], protocol[f"outer_{split}_origins"]):
            raise ValueError("the original benchmark origins have changed")
    starts = {split: np.asarray(index, dtype=np.int64) for split, index in protocol["fit_starts"].items()}
    starts["val"] = np.asarray(data["val_origins"], dtype=np.int64) - data["seq_len"]
    mean, std = (np.asarray(protocol["point_scaler_"+name], np.float32) for name in ("mean", "scale"))
    marks = (periodic_features_from_dates(data["dates"], args.dataset)
             if args.exog == "on" else np.zeros((len(values), 4), dtype=np.float32))
    series = (values - mean)/std
    windows = benchmark.BenchmarkWindows(series, marks, data["seq_len"], horizon)
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")
    torch.set_num_threads(2)
    pipeline.seed_all(args.seed)
    a0 = pipeline.load_trusted(a0_file)
    model = A0Forecast(SimpleNamespace(**a0["identity"]["model_config"]))
    model.core.load_state_dict(a0["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    saved = pipeline.load_trusted(point_file)
    if saved["A0_sha256"] != a0_sha:
        raise ValueError("point bundle was fitted on a different A0")
    anchor = saved["bundles"]["F03+R3"]
    router = load_history_router(saved["router"])
    clone = pipeline.replay_full_model(model, anchor)
    opts = SimpleNamespace(**{**source_config, "registry": args.registry, "gpu": args.gpu,
                              "flow_epochs": args.flow_epochs, "batches_per_epoch": args.batches_per_epoch})
    settings = benchmark.benchmark_settings(opts, data, out)
    settings.benchmark_decoder = (torch.from_numpy(mean), torch.from_numpy(std))
    settings.flow_lrs = args.flow_lrs
    channels = values.shape[1]

    def arrays(index, *, train=False):
        record = pipeline.extract(model, windows, index, settings, device, need_design=False)
        record = pipeline.attach_replay(record, anchor, model, windows, index, device, settings, model=clone)
        q = route_history_router(router, benchmark.window_keys(record, channels)) if train else None
        return benchmark.flow_arrays(record, anchor, a0_sha, channels, settings, device, q)

    print("REPLAY VAL", source, flush=True)
    validation = arrays(starts["val"])
    original_payload = pipeline.load_trusted(original_flow)
    if (original_payload["A0_sha256"] != a0_sha or original_payload["point_bundle_sha256"] != point_sha or
            original_payload["sampling_protocol"] != ENVIRONMENT_FREE_SAMPLING):
        raise ValueError("original Flow was fitted on a different point system")
    nonnegative = args.dataset in NONNEGATIVE and bool(np.all(values[:data["train_end"]] >= 0))
    solar_hours = solar_zero_hours(values, data["dates"], data["train_end"]) if args.dataset == "Solar" else None
    if solar_hours is not None:
        pipeline.write_json(out/"solar_train_support.json", dict(
            zero_channel_hours=solar_hours[1], train_end=data["train_end"], minimum_days=14))

    def mask_for(index):
        if solar_hours is None:
            return None
        hours, zeros = solar_hours
        return zeros[hours[index[:, None] + data["seq_len"] + np.arange(horizon)]]

    val_mask = mask_for(starts["val"])
    candidates = {}
    fit, parameters = None, None
    val_stats = history_context(series, starts["val"], data["seq_len"])

    def score(profile, val_arrays, checkpoint):
        settings.flow_dim = val_arrays["condition"].shape[-1]
        settings.benchmark_residual_scale = (profile == "scaled")
        settings.benchmark_time_correlation = TIME_CORRELATION if profile == TEMPORAL else 0.
        bank = pipeline.flow_bank(settings, MODE, channels, horizon).to(device)
        payload = pipeline.load_trusted(checkpoint)
        bank.load_state_dict(payload["state_dict"], strict=True)
        calibration, report = fit_calibration(bank, val_arrays, settings, device, nonnegative, val_mask)
        candidates[profile] = (calibration, report, checkpoint)
        selected = report["selected"]
        report["selected_CRPS"] = next(row["VAL_ProbTS_CRPS"] for row in report["candidates"]
                                       if all(row[k] == v for k, v in selected.items()))
        print("VAL", profile, selected, report["selected_CRPS"], flush=True)

    score(ORIGINAL, validation, original_flow)
    if any(profile != ORIGINAL for profile in args.profiles):
        print("REPLAY TRAIN", source, flush=True)
        fit = arrays(starts["flow"], train=True)
        train_stats = history_context(series, starts["flow"], data["seq_len"])
        parameters = residual_scale(fit, train_stats[1])
        if "scaled" in args.profiles:
            pipeline.write_json(out/"residual_scale.json", dict(
                train_window_count=len(starts["flow"]), channel_rms=parameters[0],
                channel_typical_history_std=parameters[1]))
        for profile in (p for p in args.profiles if p != ORIGINAL):
            tr = augment(fit, profile, *train_stats, parameters, settings.flow_patch_len)
            va = augment(validation, profile, *val_stats, parameters, settings.flow_patch_len)
            settings.flow_dim = tr["condition"].shape[-1]
            settings.benchmark_residual_scale = (profile == "scaled")
            settings.benchmark_time_correlation = TIME_CORRELATION if profile == TEMPORAL else 0.
            digest = hashlib.sha256()
            for name in ("truth", "point", "condition", "q", "scale"):
                digest.update(memoryview(tr[name]).cast("B"))
            report = pipeline.train_flow_modes(
                settings, tr, va, a0_sha, point_sha, out/profile, device,
                residual_bank_sha=digest.hexdigest())
            del tr
            score(profile, va, Path(report[MODE]["checkpoint"]))
            del va
        del fit

    winner = min(candidates, key=lambda p: candidates[p][1]["selected_CRPS"])
    calibration, selected, checkpoint = candidates[winner]
    selection = dict(selected_profile=winner, validation_CRPS=selected["selected_CRPS"],
                     calibration=selected["selected"],
                     checkpoint=str(checkpoint), checkpoint_sha256=pipeline.sha256(checkpoint),
                     candidates={p: result[1] for p, result in candidates.items()},
                     physically_nonnegative=nonnegative)
    pipeline.write_json(out/"selection.json", selection)

    # TEST is replayed once, after selecting both the model and calibration entirely on VAL.
    del validation
    test_index = np.asarray(data["test_origins"], dtype=np.int64) - data["seq_len"]
    test = augment(arrays(test_index), winner, *history_context(series, test_index, data["seq_len"]),
                   parameters, settings.flow_patch_len)
    test_mask = mask_for(test_index) if calibration.zero_mask else None
    fields = FIELDS if test_mask is None else (*FIELDS, "zero_mask")
    if test_mask is not None:
        test["zero_mask"] = test_mask
    bank = pipeline.flow_bank(SimpleNamespace(flow_dim=test["condition"].shape[-1],
        flow_patch_len=settings.flow_patch_len,
        benchmark_time_correlation=TIME_CORRELATION if winner == TEMPORAL else 0.),
                              MODE, channels, horizon).to(device)
    bank.load_state_dict(pipeline.load_trusted(checkpoint)["state_dict"], strict=True)
    result = evaluate_crps_batches(
        bank, ArraySplit("official_TEST", test, fields=fields), device, settings.flow_batch_size,
        100, settings.flow_chunk_size, settings.flow_steps, settings.seed + 603, test=True,
        sampling_protocol=ENVIRONMENT_FREE_SAMPLING, benchmark_decoder=settings.benchmark_decoder,
        use_residual_scale=winner == "scaled",
        draw_transform=lambda draws, batch: calibration.apply(
            draws, settings.benchmark_decoder,
            zero_mask=batch["zero_mask"].bool() if test_mask is not None else None))
    if result["rows"] != len(test_index) or result["samples"] != 100:
        raise ValueError("TEST does not match the benchmark")
    original_score = base_report["ProbTS_CRPS"]
    pipeline.write_json(out/"metrics.json", dict(
        **selection, dataset=args.dataset, backbone=args.backbone, exog=args.exog, seed=args.seed,
        pred_len=horizon, original_TEST_CRPS=original_score, test=result,
        relative_TEST_CRPS_improvement=(original_score - result["ProbTS_CRPS"])/original_score))
    (out/"complete").write_text("complete\n", encoding="utf-8")
    print("COMPLETE", out, result["ProbTS_CRPS"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=benchmark.DATASETS, required=True)
    parser.add_argument("--backbone", choices=("patchtst", "itransformer", "dlinear"), required=True)
    parser.add_argument("--exog", choices=("on", "off"), default="off")
    parser.add_argument("--source-id", default="fpem_k2vae_short_20261211")
    parser.add_argument("--run-id", default="fpem_k2vae_short_tuning_20261212")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--profiles", nargs="+", choices=(ORIGINAL, "context", "scaled", TEMPORAL),
                        default=[ORIGINAL, "context", "scaled"])
    parser.add_argument("--flow-lrs", nargs="+", type=float, default=[.0003])
    parser.add_argument("--flow-epochs", type=int, default=6)
    parser.add_argument("--batches-per-epoch", type=int, default=100)
    args = parser.parse_args()
    if (args.exog == "on" and args.backbone == "dlinear" or
            not all(math.isfinite(x) and x > 0 for x in args.flow_lrs) or
            min(args.flow_epochs, args.batches_per_epoch) < 1):
        parser.error("invalid tuning configuration")
    args.profiles = list(dict.fromkeys((ORIGINAL, *args.profiles)))
    run(args)


if __name__ == "__main__":
    main()
