"""TRAIN-only EIIL artifact production, then full F03 without prediction caches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.predictive_env.original_eiil import (
    ORIGINAL_EIIL_PROTOCOL, fit_original_eiil_from_statistics, scalar_mse_statistics,
)
from models.predictive_env.identity_tensor_eiil import (
    fit_history_router, load_history_router, router_checkpoint, router_history_features,
)
from tools.fpem_identity_entropy_stages import SCHEMA, _router_settings, environment_signature
from tools.fpem_tslib_data import datasets_and_loaders
from utils.fpem_environment_artifacts import get_or_fit_environment


def _ordered_loader(dataset, ids, args):
    return DataLoader(Subset(dataset, ids.tolist()), batch_size=args.batch_size,
                      shuffle=False, num_workers=args.num_workers, drop_last=False)


@torch.no_grad()
def collect_teacher_statistics(model, dataset, ids, args, device):
    from tools.run_fpem_dppm_g1_r3_full import history_key
    n, c, t = len(ids), int(args.enc_in), int(args.pred_len)
    stats = tuple(torch.empty(n, dtype=torch.float32) for _ in range(3))
    summaries = np.empty((n, 256), dtype=np.float32)
    cursor = 0
    model.eval()
    for x, y, mark, _ in _ordered_loader(dataset, ids, args):
        x = x.to(device=device, dtype=torch.float32)
        y = y[:, -t:].to(device=device, dtype=x.dtype)
        mark = mark.to(device=device, dtype=x.dtype)
        p = model(x, mark)
        if p.shape != y.shape or p.shape[1:] != (t,c):
            raise ValueError("A0 and TRAIN target shape mismatch")
        batch_stats, _ = scalar_mse_statistics(p,y,device=device,chunk_size=len(x))
        end = cursor + len(x)
        for target, values in zip(stats,batch_stats):
            target[cursor:end] = values.cpu()
        summaries[cursor:end] = router_history_features(history_key(x,64).cpu()).numpy()
        cursor = end
    if cursor != n:
        raise RuntimeError("TRAIN windows dropped during environment discovery")
    return stats, summaries


@torch.no_grad()
def route_train(router, dataset, ids, args, device):
    from tools.run_fpem_dppm_g1_r3_full import history_key
    output = np.empty((len(ids), router.env_num), dtype=np.float32)
    cursor = 0
    for x, _, _, _ in _ordered_loader(dataset, ids, args):
        x = x.to(device=device,dtype=torch.float32)
        end = cursor+len(x)
        output[cursor:end] = router(history_key(x,64).cpu()).softmax(-1).numpy()
        cursor = end
    if cursor != len(ids):
        raise RuntimeError("TRAIN windows dropped during history routing")
    return output


def environment_for_dataset(cli, registry, key, a0, model, args, device, *, reuse_only=False):
    from tools.run_predictive_env_iv_patchtst import file_sha256
    base, wrapped, _ = datasets_and_loaders(args,"train")
    ids = np.arange(0,len(base),cli.train_stride,dtype=np.int64)
    if not len(ids):
        raise ValueError("empty TRAIN")
    data_sha = file_sha256(Path(args.root_path)/args.data_path)
    normalization={"type":"TSLib_full_TRAIN_standardized",
                   "mean":np.asarray(base.scaler.mean_).tolist(),"scale":np.asarray(base.scaler.scale_).tolist()}
    signature=environment_signature(cli,key,args,a0_sha256=a0.sha256,data_sha256=data_sha,
        normalization=normalization,train_scope={"type":"full_TRAIN","total_windows":len(base),"stride":cli.train_stride})
    def fit():
        if reuse_only:
            raise FileNotFoundError("prepare this exact A0's environment before F03")
        print(f"TRAIN-only EIIL: streaming {len(ids)} windows from {a0.checkpoint}",flush=True)
        statistics,summaries=collect_teacher_statistics(model,wrapped,ids,args,device)
        teacher,info=fit_original_eiil_from_statistics(statistics,(len(ids),args.pred_len,args.enc_in),
            steps=cli.eiil_steps,lr=cli.eiil_lr,seed=cli.seed,env_num=cli.env_num,
            balance_weight=cli.eiil_balance,sample_id=ids,device=device,chunk_size_effective=args.batch_size)
        router,router_info=fit_history_router(summaries,teacher,summarized_channels=int(args.enc_in),
            source_split="train",**_router_settings(cli))
        return teacher,router_checkpoint(router,router_info),{"teacher":info,"router":router_info}
    teacher,payload,meta=get_or_fit_environment(registry.root,key,signature,ids,fit)
    return wrapped,ids,payload,meta


def run_streamed_stage(cli, registry, key, device):
    from tools.run_fpem import a0_for_run, publish_point, write_json
    from tools.fpem_full_model_f03 import fit_full_model_f03
    if key.backbone not in ("patchtst","itransformer"):
        raise ValueError("streamed original EIIL/full F03 queue is for PatchTST and iTransformer")
    a0,model,args=a0_for_run(cli,registry,key,device)
    train,train_ids,router_payload,meta=environment_for_dataset(cli,registry,key,a0,model,args,device,
        reuse_only=cli.streamed_f03)
    print(f"Environment artifact: {meta['artifact_dir']}",flush=True)
    if cli.mode=="environment":
        return
    output=registry.experiment_dir(key,cli.run_id)
    output.mkdir(parents=True,exist_ok=False)
    metadata=output/"metadata"; metadata.mkdir()
    write_json(metadata/"run_config.json",{**vars(cli),"a0_sha256":a0.sha256,
        "a0_checkpoint":str(a0.checkpoint),"model_config":vars(args),"environment_protocol":ORIGINAL_EIIL_PROTOCOL,
        "test_stride":1,"prediction_units":"dataset_standardized","features_persisted":False})
    write_json(metadata/"teacher_q.json",meta)
    q=route_train(load_history_router(router_payload),train,train_ids,args,device)
    val_base,val,_=datasets_and_loaders(args,"val")
    val_ids=np.arange(0,len(val_base),cli.val_stride,dtype=np.int64)
    if cli.f03_full_batch_size is None:
        cli.f03_full_batch_size=min(8,int(cli.batch_size),int(args.batch_size))
    state,info=fit_full_model_f03(cli,model,{"A":train,"val":val},{"A":train_ids,"val":val_ids},
        {"A":q},device,metadata/"F03_search",pred_len=args.pred_len)
    bundle={"schema":SCHEMA,"variant":"F03","A0_sha256":a0.sha256,"channels":args.enc_in,
        "env_num":cli.env_num,"r3_weighting":cli.r3_weighting,"f03_scope":"full",
        "components":{"full_model":state,"router":router_payload},"selection":info["selected"],
        "provenance":{"point_protocol":"identity_entropy","environment_protocol":ORIGINAL_EIIL_PROTOCOL,
            "environment_artifact":meta["artifact_dir"],"teacher_sha256":meta["q_sha256"],
            "router_sha256":meta["router_sha256"],"A0_sha256":a0.sha256,"f03_scope":"full",
            "f03_objective":info["selected"]["f03_objective"],"foil_schedule":info["selected"]["foil_schedule"],
            "selection_protocol":"VAL_SELECTED_TEST_REPORT_ONLY","training_order":"full F03 initialized from exact A0"}}
    reports={"F03":publish_point(cli,registry,key,cli.run_id,a0,model,args,bundle,device)}
    write_json(metadata/"summary.json",reports)
    (output/"complete").write_text("complete\n",encoding="utf-8")
    print(f"F03 complete: {output}",flush=True)
