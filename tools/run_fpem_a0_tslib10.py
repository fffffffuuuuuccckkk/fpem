"""Upgrade the local registry's three-epoch A0s with fixed TSLib training."""

import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from uuid import uuid4


REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "results/artifact_registry"
RUN = "fpem_a0_tslib10_20261208"
EPOCHS = 10
PATIENCE = 3
# Match scripts/fpem_final/run_classic_baselines_matrix.sh and common.sh.
PRESETS = {
    "patchtst": ("PatchTST", 128, 256, 1, 8, 1e-4),
    "itransformer": ("iTransformer", 512, 512, 3, 8, 5e-4),
    "dlinear": ("DLinear", 512, 2048, 2, 8, 1e-4),
}
BATCH_SIZES = {"Weather": 16, "Electricity": 4, "Traffic": 2}
ARCHITECTURE = ("d_model", "d_ff", "e_layers", "n_heads", "dropout")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def previous_config(directory, metadata):
    protocol = metadata.get("protocol") or {}
    if protocol.get("source_config"):
        return read_json(Path(protocol["source_config"]))
    if metadata.get("model_config"):
        return metadata["model_config"]
    for name in ("a0_original_config", "base_run_config"):
        snapshot = read_json(directory / f"{name}.json")
        if snapshot:
            return snapshot
        if metadata.get(name):
            original = read_json(Path(metadata[name]))
            if original:
                return original
    return {}


def make_job(branch, stats):
    old = branch / "preferred"
    if not (old / "checkpoint.pt").is_file():
        return None
    dataset, pred, exog, backbone, seed = branch.relative_to(REGISTRY / "A0").parts
    if backbone not in PRESETS:
        return None
    provenance = read_json(old / "provenance.json")
    metadata = provenance.get("metadata") or {}
    source = previous_config(old, metadata)
    protocol = metadata.get("protocol") or {}
    cap = protocol.get("epochs", source.get("warmup_epochs", source.get("train_epochs")))
    stats[f"{backbone}:{cap}"] += 1
    if cap != 3:
        return None
    if not old.is_symlink():
        raise ValueError(f"Expected versioned preferred pointer at {old}")
    if backbone == "dlinear" and exog != "exog_off":
        raise ValueError(f"TSLib DLinear does not accept an exogenous token: {old}")
    horizon, seed_num = int(pred.removeprefix("pred_")), int(seed.removeprefix("seed_"))
    for name, value in (("backbone", backbone), ("dataset_name", dataset),
                        ("pred_len", horizon), ("seed", seed_num)):
        if str(source.get(name)).lower() != str(value).lower():
            raise ValueError(f"A0 config mismatch for {name}: {old}")
    if not (Path(source["root_path"]) / source["data_path"]).is_file():
        folder = {"Weather": "weather", "ExchangeRate": "exchange_rate", "Electricity": "electricity",
                  "Traffic": "traffic", "Solar": "solar"}.get(dataset, "ETT-small")
        if not any((root / folder / source["data_path"]).is_file()
                   for root in (REPO / "dataset/all_datasets", REPO / "dataset")):
            raise FileNotFoundError(f"Missing data for {old}: {source['data_path']}")
    model, width, ff, layers, heads, rate = PRESETS[backbone]
    config = dict(source, model=model, d_model=width, d_ff=ff, e_layers=layers,
                  n_heads=heads, dropout=0.1, warmup_epochs=EPOCHS,
                  batch_size=BATCH_SIZES.get(dataset, 32), lr=rate)
    previous_metrics = metadata.get("metrics") or {}
    same_architecture = all(source.get(k) == config[k] for k in ARCHITECTURE)
    if protocol:
        third_epoch = (previous_metrics.get("selected_epoch") == 3 and
                       [entry["epoch"] for entry in previous_metrics.get("history", [])] == [1, 2, 3] and
                       not protocol.get("max_train_batches") and not protocol.get("max_eval_batches"))
    else:
        # The legacy reference signature is checked when it is loaded.
        third_epoch = not source.get("max_train_batches") and not source.get("max_eval_batches")
    return {
        "id": f"{dataset}_{horizon}_{exog}_{backbone}_{seed}",
        "dataset": dataset, "horizon": horizon, "exog": exog, "backbone": backbone, "seed": seed_num,
        "checkpoint": str((old / "checkpoint.pt").resolve()),
        "source_run": old.resolve().name, "sha256": provenance["sha256"],
        "may_resume": bool(same_architecture and third_epoch),
        "config": config, "protocol": protocol,
    }


def prepare(directory):
    manifest = directory / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    stats = Counter()
    jobs = [job for branch in sorted((REGISTRY / "A0").glob("*/*/*/*/*"))
            if (job := make_job(branch, stats)) is not None]
    size_order = {"ExchangeRate": 0, "ETTh1": 1, "ETTh2": 2, "ETTm1": 3, "ETTm2": 4,
                  "Weather": 5, "Solar": 6, "Electricity": 7, "Traffic": 8}
    jobs.sort(key=lambda j: (size_order.get(j["dataset"], 9), j["horizon"], j["backbone"], j["exog"]))
    if not jobs:
        raise ValueError("No preferred A0 with a documented three-epoch cap")
    write_json(manifest, {"host": socket.gethostname(), "registry": str(REGISTRY), "run": RUN,
                          "epochs": EPOCHS, "patience": PATIENCE, "prior_caps": dict(stats), "jobs": jobs})
    print(json.dumps({"host": socket.gethostname(), "jobs": len(jobs),
                      "by_backbone": dict(Counter(j["backbone"] for j in jobs)),
                      "by_exog": dict(Counter(j["exog"] for j in jobs)),
                      "may_resume": sum(j["may_resume"] for j in jobs), "prior_caps": dict(stats)}), flush=True)


def new_args(job, use_gpu):
    from tools.fpem_tslib_data import config_args
    from utils.fpem_artifacts import ArtifactKey

    key = ArtifactKey(job["backbone"], job["dataset"], job["horizon"], job["exog"], job["seed"])
    cfg = job["config"]
    cli = SimpleNamespace(num_workers=0, extract_batch_size=cfg["batch_size"], gpu=0 if use_gpu else -1,
                          inverse=False, a0_epochs=EPOCHS, a0_lr=cfg["lr"], patience=PATIENCE,
                          lradj="type1", periodic_mode="both", data_path=None, root_path=None,
                          dataset_root=str(REPO / "dataset"))
    args = config_args(cfg, key, cli, job["protocol"])
    args.model = cfg["model"]
    return key, args


def set_preferred(registry, key, record, job):
    from utils.fpem_artifacts import _file_lock

    alias = registry.preferred_a0_path(key).parent
    with _file_lock(registry.root / ".preferred.lock"):
        if alias.is_symlink() and alias.resolve() == record.checkpoint.parent:
            return
        current = read_json(alias / "provenance.json")
        if not alias.is_symlink() or current.get("sha256") != job["sha256"]:
            raise RuntimeError(f"Preferred A0 changed after planning: {alias}")
        staged = alias.with_name(f".preferred.{uuid4().hex}.tmp")
        try:
            staged.symlink_to(record.checkpoint.parent.name, target_is_directory=True)
            os.replace(staged, alias)
        finally:
            staged.unlink(missing_ok=True)


def epoch_three(experiment, args, job, checkpoint):
    import torch
    from tools.fpem_tslib_data import load_trusted_checkpoint
    from tools.run_predictive_env_iv_patchtst import load_shared_reference_state, reference_signature
    from utils.tools import adjust_learning_rate

    if not job["may_resume"]:
        return None
    saved = load_trusted_checkpoint(checkpoint)
    if saved.get("selected_epoch") == 3:
        experiment.model.core.load_state_dict(saved["state_dict"], strict=True)
    elif saved.get("signature", {}).get("warmup_epochs") == 3:
        expected = reference_signature(args)
        expected["warmup_epochs"] = 3
        signature = saved["signature"]
        fields = set(ARCHITECTURE) | {"warmup_epochs", "backbone", "dataset_name", "data_path",
                                      "seq_len", "pred_len", "seed", "enc_in"}
        if any(expected[k] != signature.get(k) for k in fields):
            return None
        load_shared_reference_state(experiment.model.core, saved["state_dict"])
    else:
        return None
    base, loader = experiment._get_data("val")
    score = experiment.vali(base, loader, experiment._select_criterion())
    experiment.val_history.clear()
    state = {k: value.detach().cpu().clone() for k, value in experiment.model.state_dict().items()}
    optimizer = experiment._select_optimizer()
    adjust_learning_rate(optimizer, 3, args)
    checkpoint_path = Path(args.checkpoints) / "resume_epoch3.pt"
    torch.save({"model": state, "optimizer": optimizer.state_dict(), "epoch": 2}, checkpoint_path)
    args.fpem_pmg_resume_checkpoint = str(checkpoint_path)
    return score, state


def run_job(directory, job):
    import numpy as np
    import torch
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
    from tools.fpem_tslib_data import A0Forecast, datasets_and_loaders
    from tools.run_predictive_env_iv_patchtst import file_sha256
    from utils.fpem_artifacts import ArtifactRegistry
    from utils.fpem_evaluation import test_forecaster

    key, args = new_args(job, use_gpu=True)
    registry = ArtifactRegistry(REGISTRY)
    checkpoint = registry.resolve_a0(key, run_id=job["source_run"], sha256=job["sha256"]).checkpoint
    if checkpoint.resolve() != Path(job["checkpoint"]):
        raise ValueError("A0 source path changed after planning")
    new_checkpoint = registry.a0_dir(key, RUN) / "checkpoint.pt"
    if new_checkpoint.is_file():
        record = registry.reindex_existing(new_checkpoint)
        if not (new_checkpoint.parent / "metrics.json").is_file():
            raise ValueError("Published A0 is missing metrics")
        set_preferred(registry, key, record, job)
        return
    digest = file_sha256(Path(args.root_path) / args.data_path)
    expected = job["protocol"].get("csv_sha256")
    if expected and digest != expected:
        raise ValueError("Dataset differs from the source A0 provenance")
    random.seed(key.seed)
    np.random.seed(key.seed)
    torch.manual_seed(key.seed)
    torch.cuda.manual_seed_all(key.seed)
    device = torch.device("cuda:0")

    class A0Experiment(Exp_Long_Term_Forecast):
        def __init__(self, config):
            self.splits = {}
            self.val_history = []
            super().__init__(config)

        def _acquire_device(self):
            return device

        def _build_model(self):
            return A0Forecast(self.args).float()

        def _get_data(self, flag):
            if flag not in self.splits:
                base, _, loader = datasets_and_loaders(self.args, flag)
                self.splits[flag] = (base, loader)
            return self.splits[flag]

        def vali(self, data, loader, criterion):
            loss = float(super().vali(data, loader, criterion))
            if data is self.splits["val"][0]:
                if not math.isfinite(loss):
                    raise ValueError("Nonfinite full validation loss during A0 training")
                self.val_history.append(loss)
            return loss

    scratch = directory / "scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{job['id']}.", dir=scratch) as trial:
        args.checkpoints = trial
        experiment = A0Experiment(args)
        before = epoch_three(experiment, args, job, checkpoint)
        start = 3 if before is not None else 0
        print(f"A0 {job['id']} epoch {start + 1} through at most {EPOCHS}, "
              f"lr={args.learning_rate} batch={args.batch_size} exog={args.exog_enabled}", flush=True)
        model = experiment.train("tslib_a0").eval()
        history = list(enumerate(experiment.val_history, start + 1))
        if not history:
            raise ValueError("No completed A0 training epoch")
        selected_epoch, best_loss = min(history, key=lambda result: (result[1], -result[0]))
        if before and before[0] < best_loss:
            selected_epoch = 3
            model.load_state_dict(before[1], strict=True)
        args.fpem_pmg_resume_checkpoint = ""
        args.checkpoints = str(new_checkpoint.parent)
        protocol = dict(job["protocol"], epochs=EPOCHS, selection="VAL early stopping", patience=PATIENCE,
                        lr=args.learning_rate, lradj=args.lradj, csv_sha256=digest,
                        batch_size=args.batch_size, metric_space="dataset_standardized", test_stride=1,
                        training="TSLib Exp_Long_Term_Forecast.train")
        protocol.update(source_a0_sha256=job["sha256"], source_a0_run=job["source_run"],
                        start_epoch=start + 1, last_epoch=history[-1][0], selected_epoch=selected_epoch,
                        resumed_weights_only=bool(start), max_train_batches=0, max_eval_batches=0)

        def writer(path):
            scores = {"protocol": protocol, "validation_history": history}
            for split in ("val", "test"):
                base, loader = experiment._get_data(split)
                metrics = test_forecaster(model, loader, base, args, device, output_dir=path.parent / split,
                                           save_predictions=False, setting=f"{job['id']}/{split}")
                if metrics["rows"] != len(base) or not all(math.isfinite(float(metrics[k])) for k in ("mse", "mae")):
                    raise ValueError(f"A0 {split} not complete with finite MSE/MAE")
                scores[split] = {k: v for k, v in metrics.items() if not k.endswith("_path")}
            torch.save({"format": "fpem_tslib_a0_v1", "arm": "token" if args.exog_enabled else "baseline",
                        "selected_epoch": selected_epoch, "model_config": vars(args),
                        "state_dict": {k: v.detach().cpu() for k, v in model.core.state_dict().items()}}, path)
            write_json(path.parent / "metrics.json", scores)

        record = registry.publish_a0(key, RUN, writer, origin="tslib_a0_10_epoch_upgrade",
                                     metadata={"protocol": protocol, "model_config": vars(args)})
        set_preferred(registry, key, record, job)
        print(f"PUBLISHED {record.checkpoint} {record.sha256}", flush=True)


def probe(jobs):
    import torch
    from tools.fpem_tslib_data import A0Forecast, datasets_and_loaders

    torch.set_num_threads(1)
    tested = set()
    for job in jobs:
        variant = (job["backbone"], job["exog"])
        if variant in tested:
            continue
        _, args = new_args(job, use_gpu=False)
        _, data, _ = datasets_and_loaders(args, "val")
        x, y, marks, _ = data[0]
        model = A0Forecast(args).eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(x).float()[None], torch.as_tensor(marks).float()[None])
        if list(pred.shape) != [1, job["horizon"], y.shape[-1]] or not torch.isfinite(pred).all().item():
            raise ValueError(f"Invalid A0 forward for {job['id']}")
        print(f"PROBE_OK {job['id']} {tuple(pred.shape)}", flush=True)
        tested.add(variant)


def available_gpus():
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                         "--format=csv,noheader,nounits"], text=True)
    return [int(idx) for idx, used in (row.split(",") for row in inventory.splitlines()) if int(used) <= 32]


def run_queue(directory, jobs):
    status = directory / "status"
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    running = {}
    pending = []
    for job in jobs:
        entry = status / f"{job['id']}.json"
        if read_json(entry).get("status") != "complete":
            pending.append(job)
    with (directory / "queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"QUEUE {socket.gethostname()} pending={len(pending)}", flush=True)
        failures = 0
        while pending or running:
            for gpu, (child, entry, logfile, job) in list(running.items()):
                code = child.poll()
                if code is not None:
                    logfile.close()
                    state = "complete" if code == 0 else "failed"
                    failures += int(code != 0)
                    write_json(entry, {"status": state, "returncode": code, "gpu": gpu, "log": logfile.name})
                    print(f"{state.upper()} {job['id']} gpu={gpu} exit={code}", flush=True)
                    del running[gpu]
            if pending:
                for gpu in available_gpus():
                    if gpu in running or not pending:
                        continue
                    job = pending.pop(0)
                    entry = status / f"{job['id']}.json"
                    logfile = (logs / f"{job['id']}.log").open("a")
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                    argv = [sys.executable, "-u", "-m", "tools.run_fpem_a0_tslib10", "work",
                            str(directory), "--entry", job["id"]]
                    child = subprocess.Popen(argv, cwd=REPO, env=env, stdout=logfile, stderr=subprocess.STDOUT)
                    running[gpu] = (child, entry, logfile, job)
                    write_json(entry, {"status": "running", "pid": child.pid, "gpu": gpu, "log": logfile.name})
                    print(f"START {job['id']} gpu={gpu} pid={child.pid}", flush=True)
            if pending or running:
                time.sleep(10)
        print(f"QUEUE_FINISHED failures={failures}", flush=True)
        return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "probe", "queue", "work"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--entry")
    cli = parser.parse_args()
    os.chdir(REPO)
    directory = cli.directory.resolve()
    if cli.command == "prepare":
        prepare(directory)
        return 0
    manifest = read_json(directory / "manifest.json")
    if manifest["host"] != socket.gethostname() or Path(manifest["registry"]) != REGISTRY:
        raise ValueError("Manifest belongs to another server or registry")
    jobs = manifest["jobs"]
    if cli.command == "probe":
        probe(jobs)
    elif cli.command == "queue":
        return run_queue(directory, jobs)
    else:
        run_job(directory, next(job for job in jobs if job["id"] == cli.entry))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
