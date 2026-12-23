"""Run selected matching cases from the finished FOIL-F03 registry on spare CPUs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from tools.run_fpem_original_eiil_full_f03_queue import atomic_json
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--r3-epochs", type=int, default=3)
    args = parser.parse_args()
    if min(args.parallel, args.threads, args.r3_epochs) < 1:
        parser.error("parallelism, threads and R3 epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.output/"queue.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    registry = ArtifactRegistry(source["registry"])
    inventory = {row["id"]: row for row in source["point_jobs"]}
    work = []
    for case_id in dict.fromkeys(args.cases):
        item = inventory[case_id]
        source_status = args.source_manifest.parent/"status/f03"/(case_id+".json")
        status = json.loads(source_status.read_text(encoding="utf-8"))
        if status["status"] != "complete":
            raise ValueError(f"F03 source is incomplete for {case_id}")
        key = ArtifactKey(item["backbone"], item["dataset"], item["horizon"], item["exog"], item["seed"])
        run_id = "fpem_environment_matching_20261208_"+item["a0_sha256"][:16]
        point_run = Path(status["artifact"]).name
        target = registry.variant_dir(key, run_id, "EnvironmentMatching")
        command = [sys.executable, "-u", "-m", "tools.run_fpem_environment_matching",
                    "--registry", str(registry.root), "--backbone", key.backbone, "--dataset", key.dataset,
                    "--pred-len", str(key.horizon), "--exog", key.exog[5:], "--seed", str(key.seed),
                    "--run-id", run_id, "--a0-run", item["a0_run"], "--a0-sha256", item["a0_sha256"],
                    "--matching-anchor-run", point_run, "--fit-r3-control", "--epochs", str(args.r3_epochs),
                    "--gpu", "-1", "--extract-batch-size", str(min(32, item["extract_batch"])),
                    "--matching-threads", str(args.threads)]
        work.append((case_id, command, target))
    atomic_json(args.output/"manifest.json", {"source": str(args.source_manifest), "cases": [
        {"id": case, "command": command, "target": str(target)} for case, command, target in work]})
    if hasattr(os, "nice"):
        os.nice(5)
    environment = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
                   "OPENBLAS_NUM_THREADS": str(args.threads)}

    def duty(task):
        case, command, target = task
        log = args.output/(case+".log")
        print(f"START {case}", flush=True)
        with log.open("a", encoding="utf-8") as stream:
            rc = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
        result = {"id": case, "status": "failed", "log": str(log)}
        if rc == 0 and (target/"complete.json").is_file():
            report = json.loads((target/"metrics.json").read_text(encoding="utf-8"))
            result = {"id": case, "status": "complete", "path": str(target),
                      "holdout_q_mae": {row["variant"]: row["q_mae"] for row in report["matching"]
                                        if row["split"] == "train_heldout"},
                      "test_forecast": [row for row in report["forecast"] if row["split"] == "test"],
                      "crps_status": report["crps_status"]}
        atomic_json(args.output/"status"/(case+".json"), result)
        print(f"{result['status'].upper()} {case}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        results = list(pool.map(duty, work))
    atomic_json(args.output/"summary.json", results)
    if any(row["status"] != "complete" for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
