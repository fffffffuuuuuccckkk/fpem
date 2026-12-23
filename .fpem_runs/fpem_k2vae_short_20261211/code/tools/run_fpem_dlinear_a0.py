"""Register a standard TSLib DLinear A0, reusing a completed compatible archive."""
from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from tools.fpem_tslib_data import A0Forecast, config_args, datasets_and_loaders, load_trusted_checkpoint, train_a0
from tools.run_fpem import parse_args, write_json
from tools.run_predictive_env_iv_patchtst import file_sha256
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry
from utils.fpem_evaluation import test_forecaster


def run_entry(entry, registry_root, *, gpu=0, batch_override=None, scratch=None):
    key=ArtifactKey("dlinear",entry["dataset"],entry["horizon"],"off",entry["seed"])
    registry=ArtifactRegistry(registry_root)
    run_id=entry["run_id"]
    try:
        record=registry.resolve_a0(key,run_id=run_id)
    except FileNotFoundError:
        record=None
    if record is not None:
        if not (record.checkpoint.parent/"metrics.json").is_file():
            raise ValueError("existing DLinear A0 is missing metrics")
        print(f"A0 ready: {record.checkpoint}",flush=True)
        return
    if gpu>=0 and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device=torch.device(f"cuda:{gpu}" if gpu>=0 else "cpu")
    random.seed(key.seed); np.random.seed(key.seed); torch.manual_seed(key.seed)
    if gpu>=0: torch.cuda.manual_seed_all(key.seed)
    cli=parse_args(["--backbone","DLinear","--dataset",key.dataset,"--pred-len",str(key.horizon),
        "--seed",str(key.seed),"--exog","off","--variants","A0","--run-id",run_id,
        "--gpu",str(gpu),"--a0-epochs","10","--a0-lr","0.0001","--metrics-only",
        "--extract-batch-size",str(batch_override or entry["config"]["batch_size"])])
    args=config_args(entry["config"],key,cli)
    archive=entry.get("archive")
    old_mse=None; source_sha=None
    if archive:
        source=Path(archive["checkpoint"])
        source_sha=file_sha256(source)
        if source_sha!=archive["sha256"]:
            raise ValueError("DLinear archive changed after planning")
        model=A0Forecast(args)
        model.core.load_state_dict(load_trusted_checkpoint(source),strict=True)
        model.to(device).eval().requires_grad_(False)
        old_mse=archive["mse"]
        origin="completed_standard_dlinear_baseline"
        print(f"Reusing completed DLinear baseline {source}",flush=True)
    else:
        origin="new_standard_dlinear_a0"
        with tempfile.TemporaryDirectory(prefix="dlinear_a0_",dir=scratch) as tmp:
            model=train_a0(args,device,tmp)
    protocol={"training":"TSLib Exp_Long_Term_Forecast.train", "selection":"VAL early stopping",
              "metric_space":"dataset_standardized", "test_stride":1,
              "csv_sha256":file_sha256(Path(args.root_path)/args.data_path),"exogenous_input":False,
              "source_baseline":archive,"source_checkpoint_sha256":source_sha}
    payload={"format":"fpem_tslib_a0_v1","arm":"baseline","model_config":vars(args),
             "state_dict":{k:v.detach().cpu() for k,v in model.core.state_dict().items()}}
    def writer(path):
        torch.save(payload,path)
        scores={}
        for split in ("val","test"):
            base,_,loader=datasets_and_loaders(args,split)
            score=test_forecaster(model,loader,base,args,device,output_dir=path.parent/split,
                save_predictions=False,setting=f"DLinear/{key.dataset}/{split}")
            if score["rows"]!=len(base) or not math.isfinite(float(score["mse"])):
                raise ValueError("DLinear evaluation incomplete/nonfinite")
            scores[split]={k:v for k,v in score.items() if not k.endswith("_path")}
        scores["metric_space"]="dataset_standardized"
        scores["archived_test_mse"]=old_mse
        scores["archived_mse_difference"]=None if old_mse is None else float(scores["test"]["mse"])-old_mse
        write_json(path.parent/"metrics.json",scores)
    rec=registry.publish_a0(key,run_id,writer,origin=origin,metadata={"protocol":protocol,"model_config":vars(args)},
        make_preferred=not registry.preferred_a0_path(key).exists())
    print(f"A0 ready: {rec.checkpoint}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--entry",required=True)
    p.add_argument("--gpu",type=int,default=0); p.add_argument("--batch-override",type=int)
    a=p.parse_args(); m=json.loads(a.manifest.read_text(encoding="utf-8"))
    job=next(j for j in m["dlinear_a0"] if j["id"]==a.entry)
    scratch=a.manifest.parent/"scratch"; scratch.mkdir(exist_ok=True)
    run_entry(job,m["registry"],gpu=a.gpu,batch_override=a.batch_override,scratch=scratch)


if __name__=="__main__": main()
