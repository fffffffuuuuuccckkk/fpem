#!/usr/bin/env python3
"""Run FPEM on the eight-data-set K2VAE short forecasting benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset

from models.predictive_env.foil_risk_variance import FOIL_OBJECTIVE
from models.predictive_env.periodic_exog import periodic_features_from_dates
from tools import run_fpem_colab_short_probability as pipeline
from tools.fpem_identity_entropy_stages import (
    IdentityEntropyPredictor, prepare_environment, run_identity_entropy_stages,
    window_keys,
)
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry


PROTOCOL = "k2vae_short_forward_residual_v1"
VARIANTS = ("A0", "F03", "R3", "F03+R3", "R3trick")
SINGLE_ENV_VARIANTS = ("A0", "F03", "F03+R3")
DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Solar",
            "Traffic", "ExchangeRate")


class BenchmarkWindows(Dataset):
    """Absolute window start IDs preserve the released rolling origins."""

    def __init__(self, values, marks, context, horizon):
        self.values = values
        self.marks = marks
        self.context = context
        self.horizon = horizon

    def __len__(self):
        return len(self.values) - self.context - self.horizon + 1

    def __getitem__(self, start):
        origin = start + self.context
        end = origin + self.horizon
        return (self.values[start:origin], self.values[origin:end],
                self.marks[start:origin], self.marks[origin:end])


def point_partitions(n, context, horizon):
    span = context + horizon
    fit_stop = int(n * .60)
    select_start = fit_stop + span
    select_stop = int(n * .75)
    flow_start = select_stop + span
    if min(fit_stop, select_stop - select_start, n - flow_start - span + 1) < span:
        raise ValueError("short benchmark TRAIN lacks purged point and Flow partitions")
    # Thin the inner validation only. Preserve the official VAL/TEST origins.
    return {
        "A": np.arange(fit_stop),
        "inner": np.arange(select_start, select_stop, horizon),
        "flow": np.arange(flow_start, n - span + 1),
    }


def configurations(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--backbone", choices=("patchtst", "itransformer", "dlinear"), required=True)
    p.add_argument("--exog", choices=("off", "on"), default="off")
    p.add_argument("--run-id", default="fpem_k2vae_short_20261211")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--a0-lr", type=float, default=1e-4)
    p.add_argument("--a0-epochs", type=int, default=50)
    p.add_argument("--a0-patience", type=int, default=10)
    p.add_argument("--f03-epochs", type=int, default=15)
    p.add_argument("--r3-epochs", type=int, default=8)
    p.add_argument("--flow-epochs", type=int, default=12)
    p.add_argument("--eiil-steps", type=int, default=None)
    p.add_argument("--batches-per-epoch", type=int, default=100)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--a0-only", action="store_true")
    p.add_argument("--single-environment-from", metavar="SOURCE_RUN_ID",
                   help="Reuse a completed benchmark's A0 and set all TRAIN assignments to [1,0].")
    cli = p.parse_args(argv)
    if cli.exog == "on" and cli.backbone == "dlinear":
        p.error("standard DLinear has no exogenous input")
    if min(cli.a0_epochs, cli.a0_patience, cli.f03_epochs, cli.r3_epochs,
           cli.flow_epochs, cli.batches_per_epoch) < 1:
        p.error("positive epoch and batch budgets are required")
    return cli


def benchmark_settings(cli, data, out):
    args = ["--output-dir", str(out), "--registry", str(cli.registry),
            "--seed", str(cli.seed), "--gpu", str(cli.gpu), "--resume",
            "--flow-val-samples", "100", "--flow-test-samples", "100",
            "--flow-epochs", str(cli.flow_epochs), "--flow-steps", "12",
            "--flow-lrs", "0.0001", "0.0003",
            "--point-epochs", str(cli.r3_epochs),
            "--head-lrs", "0.00005,0.0001",
            "--variation-lrs", "0.0003,0.001"]
    if cli.eiil_steps is not None:
        args += ["--eiil-steps", str(cli.eiil_steps)]
    settings = pipeline.parse_args(args)
    channels = data["values"].shape[-1]
    settings.backbone = cli.backbone
    settings.dataset = settings.dataset_name = cli.dataset
    settings.seq_len, settings.pred_len = data["seq_len"], data["pred_len"]
    settings.freq = data["freq"]
    settings.exog_enabled = cli.exog == "on"
    settings.r3_training = "environment_confidence"
    settings.r3_env_balance = "0.1"
    settings.r3_env_center = "0.05"
    settings.r3_conf_shrinkage = 1.
    settings.r3_distill_weight = 0.
    settings.flow_family = "environment_guided"
    settings.flow_modes = ["environment_guided"]
    settings.flow_env_objective = "convex"
    settings.flow_env_balance = [.1]
    settings.flow_env_mmd = [0.]
    settings.flow_env_distill = 0.
    settings.flow_mmd_dim = 8
    settings.flow_mmd_steps = 2
    settings.flow_selection_metric = "ProbTS_CRPS"
    settings.flow_batches_per_epoch = cli.batches_per_epoch
    settings.flow_batch_size = max(1, min(8, 1024 // channels))
    settings.extract_batch_size = max(1, min(32, 4096 // channels))
    settings.batch_size = 8 * channels
    settings.f03_full_batch_size = settings.extract_batch_size
    settings.f03_full_microbatch_size = max(1, min(4, 512 // channels))
    settings.f03_scope = "full"
    settings.f03_objective = FOIL_OBJECTIVE
    settings.f03_full_epochs = cli.f03_epochs
    settings.f03_batches_per_epoch = cli.batches_per_epoch
    settings.r3_batches_per_epoch = cli.batches_per_epoch
    settings.a0_lr, settings.a0_epochs, settings.a0_patience = cli.a0_lr, cli.a0_epochs, cli.a0_patience
    settings.a0_batch_size = settings.extract_batch_size
    settings.a0_batches_per_epoch = cli.batches_per_epoch
    settings.selection_split = "val"
    settings.epochs = settings.point_epochs
    return settings


def flow_arrays(record, bundle, sha, channels, settings, device, q=None):
    details = IdentityEntropyPredictor(bundle, a0_sha256=sha, device=device).details(record)
    shift = record["shift"]
    n = len(record["channel"]) // channels
    horizon = settings.pred_len

    def sequence(flat):
        return np.ascontiguousarray(flat.reshape(n, channels, horizon).transpose(0, 2, 1),
                                    dtype=np.float32)

    context = record["key"].reshape(n, channels, -1)
    if "history_exog" in record:
        marks = np.broadcast_to(record["history_exog"][:, None], (n, channels,
                                record["history_exog"].shape[-1]))
        context = np.concatenate((context, marks), axis=-1)
    arrays = {"point": sequence(details["point"] + shift),
              "invariant": sequence(details["invariant"] + shift),
              "truth": sequence(record["y"] + shift),
              "condition": np.ascontiguousarray(np.broadcast_to(context[:, :, None],
                           (n, channels, math.ceil(horizon/settings.flow_patch_len),
                            context.shape[-1]))),
              "scale": np.ones((n, 1, channels), np.float32)}
    if q is not None:
        arrays["q"] = np.ascontiguousarray(q, dtype=np.float32)
    return arrays


def check_contract(dataset, data):
    context, horizon = data["seq_len"], data["pred_len"]
    if context != horizon or horizon != (30 if dataset == "ExchangeRate" else 24):
        raise ValueError("history or horizon differs from the short benchmark")
    shape = data["values"].shape
    expected_channels = {"Electricity": 370, "Solar": 137, "Traffic": 963,
                         "ExchangeRate": 8}
    expected_windows = {"Electricity": 7, "Solar": 7, "Traffic": 7,
                        "ExchangeRate": 5, "ETTh1": 30, "ETTh2": 30,
                        "ETTm1": 120, "ETTm2": 120}
    if shape[1] != expected_channels.get(dataset, 7) or len(data["test_origins"]) != expected_windows[dataset]:
        raise ValueError("raw channels or TEST origins differ from the benchmark")
    val, test = (np.asarray(data[k], dtype=np.int64) for k in ("val_origins", "test_origins"))
    if not (val[0] == data["train_end"] and val[-1]+horizon <= test[0]
            and test[-1]+horizon <= len(data["values"])):
        raise ValueError("benchmark TRAIN/VAL/TEST labels overlap or have wrong bounds")


def single_environment(windows):
    """Scope the point experiment's [1,0] assignment to this benchmark."""
    from models.predictive_env.identity_tensor_eiil import SampleHistoryRouter, router_checkpoint

    probabilities = np.zeros((windows, 2), dtype=np.float32)
    probabilities[:, 0] = 1.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        router = SampleHistoryRouter(env_num=2)
        for parameter in router.parameters():
            parameter.zero_()
        router.network[-1].bias[1] = -1000.
    info = {"control": "SingleEnv", "assignment": [1., 0.],
            "point_TRAIN_windows": windows,
            "q_sha256": hashlib.sha256(probabilities.tobytes()).hexdigest()}
    return probabilities, router_checkpoint(router, {"control": "SingleEnv", "assignment": [1., 0.]}), info


def point_mass_crps(record, channels, scaler):
    """All 100 identical A0 trajectories have the same quantile at every level."""
    shift = record["shift"]
    target = (record["y"] + shift).reshape(-1, channels, record["y"].shape[1])
    forecast = (record["a0"] + shift).reshape(target.shape)
    mean, std = (scaler[name].reshape(1, channels, 1) for name in ("mean", "scale"))
    target = target * std + mean
    forecast = forecast * std + mean
    mass = np.abs(target).sum(axis=(1, 2), dtype=np.float64).clip(min=1e-8)
    return float((np.abs(forecast - target).sum(axis=(1, 2), dtype=np.float64) / mass).mean())


def main(argv=None):
    from models.predictive_env.identity_tensor_eiil import load_history_router, route_history_router
    from tools.fpem_k2vae_short_a0 import a0_args, fit_a0
    from tools.fpem_k2vae_short_data import prepare_data

    cli = configurations(argv)
    data = prepare_data(cli.dataset, cli.repo_root, cli.cache_root)
    check_contract(cli.dataset, data)
    print("DATA", cli.dataset, data["values"].shape, data["seq_len"],
          data["train_end"], list(data["test_origins"][:2]), flush=True)
    if cli.prepare_only:
        return
    device = torch.device(f"cuda:{cli.gpu}" if cli.gpu >= 0 else "cpu")
    torch.set_num_threads(2)
    pipeline.seed_all(cli.seed)
    registry = ArtifactRegistry(cli.registry)
    horizon = data["pred_len"]
    channels = data["values"].shape[1]
    key = ArtifactKey(cli.backbone, cli.dataset, horizon, cli.exog == "on", cli.seed)
    control_source = cli.single_environment_from
    active_variants = SINGLE_ENV_VARIANTS if control_source else VARIANTS
    a0_out = registry.a0_dir(key, control_source or cli.run_id)
    out = registry.experiment_dir(key, cli.run_id)
    settings = benchmark_settings(cli, data, out)
    ids = point_partitions(data["train_end"], data["seq_len"], horizon)
    ids["A"] = ids["A"][ids["A"] >= data.get("train_origin_start", data["seq_len"]) - data["seq_len"]]
    ids.update(val=np.asarray(data["val_origins"]) - data["seq_len"],
               test=np.asarray(data["test_origins"]) - data["seq_len"])
    values = data["values"]
    # The forward residual holdout never contributes to the fitted point scaler.
    prefix_end = int(ids["A"][-1]) + data["seq_len"] + horizon
    mean = values[:prefix_end].mean(0, dtype=np.float64).astype(np.float32)
    scale = values[:prefix_end].std(0, dtype=np.float64).astype(np.float32)
    scale[scale <= 1e-8] = 1.
    prefix = {"mean": mean, "scale": scale}
    raw_space = {"mean": np.zeros_like(mean), "scale": np.ones_like(scale)}
    settings.benchmark_decoder = (torch.from_numpy(mean), torch.from_numpy(scale))
    marks = (periodic_features_from_dates(data["dates"], cli.dataset)
             if settings.exog_enabled else np.zeros((len(values), 4), dtype=np.float32))
    dataset = BenchmarkWindows((values - mean) / scale, marks, data["seq_len"], horizon)
    data_sha = hashlib.sha256(values.tobytes()).hexdigest()
    manifest = {"protocol": PROTOCOL, "config": {k: v for k, v in vars(cli).items()
                if k not in ("repo_root", "registry", "cache_root", "gpu", "prepare_only", "a0_only",
                             "single_environment_from")},
                "data_sha256": data_sha, "source": data.get("metadata", {}),
                "shape": list(values.shape), "context": data["seq_len"], "horizon": horizon,
                "train_end": data["train_end"], "outer_VAL_origins": data["val_origins"],
                "outer_TEST_origins": data["test_origins"],
                "fit_starts": {k: v.tolist() for k, v in ids.items() if k in ("A","inner","flow")},
                "point_scaler_end": prefix_end, "point_scaler_mean": mean, "point_scaler_scale": scale,
                "point_selection": "purged TRAIN inner holdout",
                "flow_selection": "official VAL origins, original-unit ProbTS_CRPS, 100 draws",
                "flow_environment": "training-only frozen Router probabilities; environment-free forecast",
                "metrics": "official original-unit normalized quantile CRPS and diagnostic standardized empirical CRPS"}
    if control_source:
        reference = registry.experiment_dir(key, control_source)
        if reference == out or not (reference/"complete").is_file():
            raise ValueError("single environment requires a completed source and a separate run ID")
        reference_protocol = json.loads((reference/"protocol.json").read_text(encoding="utf-8"))
        reference_config = {**manifest["config"], "run_id": control_source}
        if (reference_protocol["protocol"] != PROTOCOL or reference_protocol["config"] != reference_config or
                reference_protocol["data_sha256"] != data_sha or
                not all(np.array_equal(reference_protocol[name], manifest[name])
                        for name in ("outer_VAL_origins", "outer_TEST_origins",
                                     "point_scaler_mean", "point_scaler_scale"))):
            raise ValueError("source and single-environment benchmark configurations differ")
        a0_sha = pipeline.sha256(a0_out/"checkpoint.pth")
        source_scores = json.loads((reference/"metrics.json").read_text(encoding="utf-8"))
        if source_scores["A0_sha256"] != a0_sha:
            raise ValueError("source benchmark and A0 checkpoint disagree")
        manifest["environment_control"] = {"name": "SingleEnv", "assignment": [1., 0.],
                                           "source_run": control_source, "A0_sha256": a0_sha}
    manifest_file = out / "protocol.json"
    if manifest_file.exists():
        prior = json.loads(manifest_file.read_text(encoding="utf-8"))
        expected = pipeline.write_json
        # The JSON helper normalizes numpy arrays and handles atomic publication.
        with tempfile.TemporaryDirectory() as scratch:
            fresh = Path(scratch) / "manifest.json"
            expected(fresh, manifest)
            if json.loads(fresh.read_text(encoding="utf-8")) != prior:
                raise ValueError("refusing to resume an incompatible benchmark run")
    else:
        pipeline.write_json(manifest_file, manifest)
    if (out/"complete").is_file() and (out/"metrics.json").is_file():
        print("REUSE", out, flush=True)
        return

    from torch.utils.data import Subset
    print("STAGE A0", a0_out, flush=True)
    model = fit_a0(settings, {"train": Subset(dataset, ids["A"].tolist()),
                              "val": Subset(dataset, ids["inner"].tolist()),
                              "metric_mean": mean, "metric_scale": scale}, a0_out, device)
    a0_sha = pipeline.sha256(a0_out/"checkpoint.pth")
    if cli.a0_only:
        return

    point_file = out/"point_bundles.pt"
    def extract(index):
        return pipeline.extract(model, dataset, index, settings, device, need_design=False)

    train_record = extract(ids["A"]) if not point_file.exists() else None
    if point_file.exists():
        saved = pipeline.load_trusted(point_file)
        if saved["A0_sha256"] != a0_sha:
            raise ValueError("selected point forecast belongs to another A0")
        bundles, router, environment_info = saved["bundles"], saved["router"], saved["environment_info"]
    else:
        print("STAGE EIIL/F03/R3", out, flush=True)
        if control_source:
            teacher_q, router, environment_info = single_environment(len(ids["A"]))
        else:
            source_args = a0_args(settings, channels)
            teacher_q, router, environment_info = prepare_environment(
                cli.registry, key, train_record, source_args, settings, a0_sha256=a0_sha,
                data_sha256=data_sha, normalization={"type":"early_TRAIN", **prefix},
                train_scope={"name":PROTOCOL, "start":0, "stop":len(ids["A"])})
        inner = extract(ids["inner"])
        official_val = extract(ids["val"])
        # This API's report-only test slot is filled by VAL; actual TEST is unopened.
        stage_ids = {"A":ids["A"], "val":ids["inner"], "test":ids["val"]}
        with tempfile.TemporaryDirectory(prefix="point_attempt_", dir=out) as scratch:
            settings.output = Path(scratch)
            settings.case_key = f"{cli.backbone}/{cli.dataset}/pred_{horizon}/{cli.exog}"
            bundles = run_identity_entropy_stages(
                settings, {"A":train_record,"val":inner,"test":official_val},
                {"A0_sha256":a0_sha, "q_sha256":environment_info.get("q_sha256"),
                 "router_sha256":environment_info.get("router_sha256"),
                 "environment_artifact":environment_info.get("artifact_dir")},
                None, teacher_q, channels, active_variants, router_payload=router,
                full_context={"a0_model":model, "datasets":dict.fromkeys(stage_ids,dataset),
                              "sample_ids":stage_ids, "scratch":scratch})
            stage = Path(scratch)/"identity_entropy_stages"
            for source in stage.rglob("*.json"):
                report = out/"point_training_diagnostics"/source.relative_to(stage)
                report.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, report)
            pipeline.atomic_torch_save({"A0_sha256":a0_sha,"bundles":bundles,"router":router,
                                        "environment_info":environment_info}, point_file)
        del train_record, inner, official_val
    point_sha = pipeline.sha256(point_file)
    anchor = bundles["F03+R3"]

    def replay(index, clone=None):
        return pipeline.attach_replay(extract(index), anchor, model, dataset, index,
                                      device, settings, model=clone)

    print("STAGE FLOW", out, flush=True)
    clone = pipeline.replay_full_model(model, anchor)
    flow_record, val_record = replay(ids["flow"], clone), replay(ids["val"], clone)
    del clone
    q = route_history_router(load_history_router(router), window_keys(flow_record, channels))
    training = flow_arrays(flow_record, anchor, a0_sha, channels, settings, device, q)
    validation = flow_arrays(val_record, anchor, a0_sha, channels, settings, device)
    del flow_record
    settings.flow_dim = training["condition"].shape[-1]
    flow_out = out/"F03+R3+Flow"
    digest = hashlib.sha256()
    for name in ("truth", "point", "condition", "q"):
        digest.update(memoryview(training[name]).cast("B"))
    fit_digest = digest.hexdigest()
    reported = pipeline.train_flow_modes(settings, training, validation, a0_sha, point_sha,
                                         flow_out, device, residual_bank_sha=fit_digest)
    del training, validation
    print("STAGE TEST", out, flush=True)
    test_record = replay(ids["test"])
    test = flow_arrays(test_record, anchor, a0_sha, channels, settings, device)
    scores = pipeline.flow_test(settings, test, reported, a0_sha, point_sha, flow_out,
                                device, residual_bank_sha=fit_digest)
    flow_score = scores["modes"]["environment_guided"]["test"]
    if flow_score["rows"] != len(ids["test"]) or flow_score["samples"] != 100:
        raise ValueError("TEST did not cover the prescribed origins and samples")
    point_rows = pipeline.point_report_rows(
        bundles, active_variants, model, a0_sha, {"val":dataset,"test":dataset},
        {"val":ids["val"],"test":ids["test"]}, {"val":val_record,"test":test_record},
        prefix, raw_space, device, settings, anchor_bundle=anchor)
    pipeline.save_point_variant_reports(
        out, bundles, point_rows, a0_sha, point_sha,
        a0_reference=str(a0_out/"checkpoint.pth"))
    pipeline.save_csv(out/"point_metrics.csv", point_rows)
    if control_source:
        a0_scores = json.loads((out/"A0"/"metrics.json").read_text(encoding="utf-8"))
        for split, record in (("val", val_record), ("test", test_record)):
            a0_scores[split]["ProbTS_CRPS"] = point_mass_crps(record, channels, prefix)
            a0_scores[split]["samples"] = 100
        a0_scores["sampling_protocol"] = "A0 point mass, 100 identical forecast trajectories"
        pipeline.write_json(out/"A0"/"metrics.json", a0_scores)
    pipeline.write_json(flow_out/"metrics.json", scores)
    pipeline.write_json(out/"metrics.json", {
        "protocol": PROTOCOL, "A0_sha256":a0_sha, "point_bundle_sha256":point_sha,
        "environment":environment_info, "point":point_rows, "flow":scores,
        "ProbTS_CRPS":flow_score["ProbTS_CRPS"],
        "test_origins":data["test_origins"], "test_trajectories_per_window":100})
    (out/"complete").write_text("complete\n", encoding="utf-8")
    print("COMPLETE", out, flow_score["ProbTS_CRPS"], flush=True)


if __name__ == "__main__":
    main()
