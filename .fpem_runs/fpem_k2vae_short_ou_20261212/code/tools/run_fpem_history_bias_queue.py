"""Run and summarize a manifest of independent frozen-A0 history-bias cases."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def run_case(case, manifest, root):
    case_id = f"{case['backbone']}_{case['dataset']}_{case['pred_len']}_exog_{case['exog']}"
    log = root / "logs" / f"{case_id}.log"
    status = root / "logs" / f"{case_id}.json"
    config = dict(manifest.get("probe", {}), **case)
    config.update(registry=manifest["registry"], dataset_root=manifest["dataset_root"], run_id=manifest["run_id"])
    command = [sys.executable, "-u", "-m", "tools.run_fpem_history_bias_probe"]
    for key, value in config.items():
        values = value if isinstance(value, list) else [json.dumps(value) if isinstance(value, dict) else value]
        command += ["--" + key.replace("_", "-"), *map(str, values)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\nSTART {datetime.now(timezone.utc).isoformat()}\n")
        stream.flush()
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        print(f"START {case_id} pid={process.pid}", flush=True)
        code = process.wait()
    status.write_text(json.dumps({"case": case_id, "exit_code": code, "command": command,
                    "state": "complete" if code == 0 else "failed"}, indent=2) + "\n", encoding="utf-8")
    print(f"{'COMPLETE' if code == 0 else 'FAILED'} {case_id} code={code}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    from tools.fpem_history_bias_report import aggregate
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = args.manifest.parent
    (root / "logs").mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        return aggregate(args.manifest)
    if args.parallel < 1 or len(manifest["cases"]) < 1:
        parser.error("Expected a positive worker count and at least one case")
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        tasks = [pool.submit(run_case, case, manifest, root) for case in manifest["cases"]]
        codes = [task.result() for task in tasks]
    aggregate(args.manifest)
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
