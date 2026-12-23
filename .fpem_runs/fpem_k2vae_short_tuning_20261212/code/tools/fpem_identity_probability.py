"""Strict single-forward-holdout probability training for any supported A0 config.

Invoked by run_fpem --mode probability. An A0 trained on the complete TRAIN
cannot supply strictly out-of-sample TRAIN residuals. This runner therefore
fits a new prefix-only A0 (or resumes its exact checkpoint) and never replaces
the ordinary registry A0. All metrics are in standard TSLib TRAIN scale.
"""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tools.fpem_tslib_data import config_args, datasets_and_loaders, read_json
from tools.fpem_identity_entropy_stages import (IdentityEntropyPredictor, prepare_environment,
                                               ORIGINAL_EIIL_PROTOCOL,
                                               run_identity_entropy_stages)
from tools import run_fpem_colab_short_probability as shared
from tools.fpem_flow_evaluation import (
    SOFT_MIXTURE_SAMPLING, GAUSSIAN_PRIOR_SAMPLING, ENVIRONMENT_FREE_SAMPLING,
)


def guided_flow_arrays(record, bundle, a0_sha, prefix, full, channels, patch_len, device, *, factor_prior=False):
    """Only observed input features enter the Flow condition, for every split."""
    predictor = IdentityEntropyPredictor(bundle, a0_sha256=a0_sha, device=device)
    if predictor.router is not None:
        raise ValueError("environment-free Flow requires a point bundle without a Router")
    details = predictor.details(record, factors=factor_prior)
    flat, horizon = details["point"].shape
    n = flat // channels
    channel = np.asarray(record["channel"], np.int64)
    if flat != n*channels or not np.array_equal(channel, np.tile(np.arange(channels), n)):
        raise ValueError("expected aligned full-window Flow rows")

    def decoded(values):
        value = shared.prefix_to_tslib(values + record["shift"], channel, prefix, full)
        return np.ascontiguousarray(value.reshape(n, channels, horizon).transpose(0, 2, 1), dtype=np.float32)

    confidence = bundle.get("provenance", {}).get("r3_training") == "environment_confidence"
    keys = record["key"].reshape(n, channels, 64)
    if factor_prior:
        for name in ("ratio","shift"):
            keys = np.concatenate((keys,record[name].reshape(n,channels,1)),axis=-1)
        history_factors = np.concatenate((record["factor_history"],details["factors"]),axis=1)
        keys = np.concatenate((keys,np.broadcast_to(history_factors[:,None,:],
                               (n,channels,history_factors.shape[-1]))),axis=-1)
    elif confidence:
        from tools.fpem_guided_r3 import confidence_design_windows
        exog_dim = record["history_exog"].shape[-1] if "history_exog" in record else 0
        _, z = confidence_design_windows(record, np.arange(n), channels, exog_dim)
        keys = z.reshape(n, channels, -1)
    if "history_exog" in record and not confidence:
        exog = record["history_exog"]
        if exog.ndim != 2 or len(exog) != n:
            raise ValueError("exogenous history summary does not match the Flow windows")
        known = np.broadcast_to(exog[:, None, :], (n, channels, exog.shape[-1]))
        keys = np.concatenate((keys, known), axis=-1)
    condition = np.broadcast_to(keys[:,:,None,:],(n,channels,math.ceil(horizon/patch_len),keys.shape[-1]))
    arrays = {"condition":condition,
              "point":decoded(details["point"]), "invariant":decoded(details["invariant"]),
              "truth":decoded(record["y"]), "scale":np.ones((n, 1, channels), np.float32),
              "sample_id":np.asarray(record["start"],np.int64)[::channels]}
    if factor_prior:
        arrays["factors"] = details["factors"]
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("nonfinite environment-free Flow inputs")
    return arrays, {"windows":n, "condition_dim":keys.shape[-1], "point_anchor":bundle["variant"],
                    "residual_units":"TSLib_full_TRAIN_standardized", "router_used":False}


def flow_train_teacher(record, channels, teacher_info, parts, cli, a0_sha, csv_sha, span, device):
    """Continue fixed-prefix EIIL using only the later purged TRAIN outcomes."""
    from models.predictive_env.original_eiil import fit_fixed_reference_assignments

    folder = Path(teacher_info["artifact_dir"])
    saved = read_json(folder/"environment_meta.json")
    signature = saved["identity"]["signature"]
    early = saved["fit_metadata"]["teacher"]
    if (saved["config_sha256"] != teacher_info["config_sha256"] or signature["a0_sha256"] != a0_sha
            or signature["data_sha256"] != csv_sha or signature["algorithm"] != ORIGINAL_EIIL_PROTOCOL
            or saved["file_sha256"]["assignments_train.npz"] != teacher_info["q_sha256"]
            or shared.sha256(folder/"assignments_train.npz") != teacher_info["q_sha256"]
            or early["source_split"] != "TRAIN_only"):
        raise ValueError("later TRAIN environment supervision requires the exact frozen prefix EIIL")
    ids = np.asarray(record["start"],np.int64)[::channels]
    expected = np.arange(*parts["flow_fit"],cli.train_stride,dtype=np.int64)
    with np.load(folder/"assignments_train.npz",allow_pickle=False) as data:
        early_ids = data["sample_id"]
    if (not np.array_equal(ids,expected) or len(early_ids)!=early["sample_count"]
            or not np.array_equal(early_ids,np.arange(*parts["point_fit"],cli.train_stride))
            or max(early_ids[-1],parts["point_select"][1]-1)+span > ids[0]):
        raise ValueError("environment supervision needs disjoint early-point and Flow TRAIN windows")
    a0 = record["a0"].reshape(len(ids),channels,-1)
    truth = record["y"].reshape(a0.shape)
    shift = record["shift"].reshape(len(ids),channels,1)
    gradient = np.empty(len(ids), np.float32)
    for start in range(0,len(ids),64):
        chunk = slice(start,start+64)
        gradient[chunk] = 2*((a0[chunk]-truth[chunk])*(a0[chunk]+shift[chunk])).mean((1,2))
    count = len(early_ids)
    fixed_sum = count*np.asarray(early["environment_gradients"], np.float64)
    q, final = fit_fixed_reference_assignments(gradient,fixed_sum,count,steps=signature["steps"],
                 lr=signature["lr"],seed=signature["seed"]+811,device=device)
    return q, {"source":"TRAIN_only_anchored_original_EIIL","prefix_teacher_sha256":teacher_info["q_sha256"],
                "prefix_rows":count,"flow_train_rows":len(ids),"joint_probe_gradients":final.tolist()}


def run_probability(cli, registry, key, device):
    f03_scope=getattr(cli,"f03_scope","head")
    flow_anchor=getattr(cli,"flow_anchor","F03+R3")
    config = config_args(read_json(cli.a0_config), key, cli)
    if getattr(cli,"f03_scope","head")=="full" and getattr(cli,"f03_full_batch_size",None) is None:
        cli.f03_full_batch_size=min(int(config.batch_size),int(cli.batch_size),8)
    source_csv = Path(config.root_path)/config.data_path
    base, wrapped = {}, {}
    for split in ("train", "val", "test"):
        base[split], wrapped[split], _ = datasets_and_loaders(config, split)
    parts = shared.partition_windows(len(base["train"]), config.seq_len+config.pred_len)
    full = {"mean":np.asarray(base["train"].scaler.mean_,np.float32),
            "scale":np.asarray(base["train"].scaler.scale_,np.float32)}
    prefix_rows = parts["point_fit"][1]+config.seq_len+config.pred_len-1
    early = base["train"].scaler.inverse_transform(base["train"].data_x[:prefix_rows])
    prefix = {"mean":early.mean(0).astype(np.float32), "scale":early.std(0).astype(np.float32)}
    prefix["scale"][prefix["scale"]<1e-7] = 1.
    scaled = {name:shared.PrefixScaledDataset(wrapped[name],full["mean"],full["scale"],
              prefix["mean"],prefix["scale"]) for name in wrapped}
    output = registry.experiment_dir(key,cli.run_id)
    pilot = SimpleNamespace(**vars(cli))
    pilot.a0_protocol="point_prefix_only_identity_entropy_v1"
    pilot.a0_epochs=config.train_epochs; pilot.a0_lr=config.learning_rate
    pilot.batch_size=config.batch_size; pilot.extract_batch_size=config.batch_size
    pilot.point_stride=cli.train_stride; pilot.flow_stride=cli.train_stride
    gaussian=cli.flow_family=="environment_gaussian_prior"
    guided=cli.flow_family=="environment_guided"
    factor_prior=cli.flow_family=="factor_prior"
    if factor_prior:
        from tools.fpem_flow_evaluation import FACTOR_PRIOR_SAMPLING
    sampling_protocol = (FACTOR_PRIOR_SAMPLING if factor_prior else ENVIRONMENT_FREE_SAMPLING if guided
                         else GAUSSIAN_PRIOR_SAMPLING if gaussian else SOFT_MIXTURE_SAMPLING)
    r3_training=getattr(cli,"r3_training","routed")
    flow_env_objective=getattr(cli,"flow_env_objective",None)
    if flow_env_objective is None:
        flow_env_objective="convex" if guided and r3_training=="environment_confidence" else "additive"
    pilot.flow_env_objective=flow_env_objective
    pilot.flow_dim=64; pilot.flow_modes=["gaussian_prior" if gaussian else cli.flow_family]
    pilot.flow_test_samples=cli.flow_samples; pilot.modulation_lambda=.75
    pilot.grad_clip=1.
    # Save immutable dataset and protocol identities before creating checkpoints.
    def serializable(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        return str(x)
    manifest_cli={k:v for k,v in vars(cli).items() if k!="resume"}
    if not factor_prior:
        for name in ("num_factors","factor_epochs","factor_lr","factor_noise_floor"):
            manifest_cli.pop(name,None)
    if r3_training=="routed":
        for name in ("r3_training","r3_env_balance","r3_env_center","r3_distill_weight"):
            manifest_cli.pop(name,None)
    if r3_training!="environment_confidence":
        manifest_cli.pop("r3_conf_shrinkage",None)
    if guided and flow_env_objective!="additive":
        manifest_cli["flow_env_objective"]=flow_env_objective
    else:
        manifest_cli.pop("flow_env_objective",None)
    if not guided:
        for name in ("flow_env_balance","flow_env_mmd","flow_env_distill","flow_mmd_steps","flow_mmd_dim"):
            manifest_cli.pop(name,None)
    if f03_scope=="head":
        for name in ("f03_scope","f03_full_batch_size","f03_full_alphas","f03_allow_mse_only",
                     "f03_objective","f03_full_epochs","f03_early_stop_patience"):
            manifest_cli.pop(name,None)
        if flow_anchor=="F03+R3":
            manifest_cli.pop("flow_anchor",None)
    if getattr(cli, "r3_weighting", "entropy") == "entropy":
        manifest_cli.pop("r3_weighting", None)
    if not gaussian:
        manifest_cli.pop("flow_prior_variance_floor",None)
    if not (gaussian or guided or factor_prior):
        manifest_cli.pop("save_flow_samples",None)
    manifest = json.loads(json.dumps({"protocol":"whole_point_system_forward_holdout_original_eiil_v1",
        "environment_protocol":ORIGINAL_EIIL_PROTOCOL,
        "source_csv":str(source_csv.resolve()),"csv_sha256":shared.sha256(source_csv),"case":str(key),
        "point_protocol":"identity_entropy","parts":parts,"prefix_scaler_rows":prefix_rows,
        "prefix_scaler":prefix,"TSLib_train_scaler":full,
        "model_config":vars(config), "config_file_sha256":shared.sha256(cli.a0_config),
        "cli":manifest_cli,
        "selection":"A0/F03/R3 on purged inner TRAIN; Flow on standard VAL CRPS; TEST report only",
        "Flow_sampling_protocol":sampling_protocol,
        "residual_source":("later purged TRAIN, point system and shared factors frozen" if factor_prior else
                           "later purged TRAIN, point model frozen and EIIL used solely in TRAIN losses" if guided
                           else "later purged TRAIN, point model/router fixed before its first label"),
        "not_multi_fold_oof":True,"metric_space":"dataset_standardized"},default=serializable))
    protocol_path=output/"protocol.json"
    if output.exists():
        if not cli.resume or not protocol_path.is_file() or read_json(protocol_path)!=manifest:
            raise ValueError("existing probability output requires --resume and exactly matching data/config")
        if (output/"complete").is_file() and (output/"metrics.json").is_file():
            print("Reused completed strict experiment:",output,flush=True); return
    else:
        output.mkdir(parents=True,exist_ok=False)
        shared.write_json(protocol_path,manifest)
    model,a0_sha,a0_info=shared.train_a0(pilot,config,scaled["train"],parts,prefix,device,output)
    channels=config.enc_in
    point_file=output/"point_bundles.pt"
    variants=tuple(dict.fromkeys((*cli.variants,flow_anchor)))
    if point_file.is_file():
        saved=shared.load_trusted(point_file)
        if saved["A0_sha256"]!=a0_sha or set(saved["bundles"])!=set(variants):
            raise ValueError("resumed point bundles do not match the fixed A0/variants")
        if saved.get("r3_weighting", "entropy") != getattr(cli, "r3_weighting", "entropy"):
            raise ValueError("point bundle uses a different R3 weighting rule")
        if saved.get("r3_training","routed") != r3_training:
            raise ValueError("point bundle uses a different R3 training mode")
        if saved.get("f03_scope","head")!=f03_scope:
            raise ValueError("point bundle uses a different F03 parameter scope")
        if saved.get("environment_protocol") != ORIGINAL_EIIL_PROTOCOL:
            raise ValueError("point bundle predates the formal environment protocol")
        bundles=saved["bundles"]
    else:
        fit_ids=np.arange(*parts["point_fit"],cli.train_stride)
        inner_ids=np.arange(*parts["point_select"],cli.val_stride)
        fit=shared.extract(model,scaled["train"],fit_ids,pilot,device,need_design=f03_scope=="head")
        if any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("A0 must remain frozen during environment discovery")
        q,router_payload,q_info=prepare_environment(registry.root,key,fit,config,cli,
            a0_sha256=a0_sha,data_sha256=manifest["csv_sha256"],
            normalization={"type":"point_prefix_only","mean":prefix["mean"].tolist(),"scale":prefix["scale"].tolist()},
            train_scope={"type":"purged_point_fit_TRAIN_prefix","point_fit":list(parts["point_fit"]),
                         "prefix_scaler_rows":prefix_rows,"stride":cli.train_stride})
        shared.write_json(output/"teacher_q.json",q_info)
        inner=shared.extract(model,scaled["train"],inner_ids,pilot,device,need_design=f03_scope=="head")
        attempt=output/("point_attempt_"+uuid.uuid4().hex[:8]); attempt.mkdir()
        settings=SimpleNamespace(**vars(cli)); settings.output=attempt
        settings.selection_split="val"; settings.full_train=True
        head={k:v.detach().cpu().clone() for k,v in model.core.head_linear.state_dict().items()} if f03_scope=="head" else None
        # Stage API's report-only test slot is an alias of inner TRAIN, not TEST.
        full_context=({"a0_model":model,
            "datasets":{"A":scaled["train"],"val":scaled["train"],"test":scaled["train"]},
            "sample_ids":{"A":fit_ids,"val":inner_ids,"test":inner_ids}}
                      if f03_scope=="full" else None)
        bundles=run_identity_entropy_stages(settings,{"A":fit,"val":inner,"test":inner},
                {"A0_sha256":a0_sha,"q_sha256":q_info["q_sha256"],"router_sha256":q_info["router_sha256"],
                 "environment_artifact":q_info["artifact_dir"]},head,q,channels,variants,
                 router_payload=router_payload,full_context=full_context)
        shared.atomic_torch_save({"A0_sha256":a0_sha,"bundles":bundles,"point_protocol":"identity_entropy",
            "environment_protocol":ORIGINAL_EIIL_PROTOCOL,
            "r3_weighting":getattr(cli, "r3_weighting", "entropy"),"f03_scope":f03_scope,
            "r3_training":r3_training},point_file)
        shared.write_json(output/"point_stage.json",{"A0_selection":a0_info,
            "point_bundle_sha256":shared.sha256(point_file),"selection":"purged_inner_TRAIN",
            "f03_scope":f03_scope})
        del fit,inner,q
    point_sha=shared.sha256(point_file)
    point_bundle=bundles[flow_anchor]
    from functools import partial
    array_builder = (partial(guided_flow_arrays,factor_prior=factor_prior) if guided or factor_prior
                     else shared.flow_arrays_identity)
    def collect(split,indices,*,clone=None):
        record=shared.extract(model,scaled[split],indices,pilot,device,need_design=f03_scope=="head")
        record=shared.attach_replay(record,point_bundle,model,scaled[split],indices,device,pilot,model=clone)
        arrays,info=array_builder(record,point_bundle,a0_sha,prefix,full,
                                                channels,cli.flow_patch_len,device)
        return record,arrays,info
    flow_ids=np.arange(*parts["flow_fit"],cli.train_stride)
    val_ids=np.arange(len(base["val"])); test_ids=np.arange(len(base["test"]))
    clone=shared.replay_full_model(model,point_bundle)
    fit_record,fit_arrays,fit_info=collect("train",flow_ids,clone=clone)
    val_record,val_arrays,val_info=collect("val",val_ids,clone=clone)
    del clone
    q_source=None
    if guided:
        fit_arrays["q"], q_source = flow_train_teacher(fit_record,channels,read_json(output/"teacher_q.json"),
            parts,cli,a0_sha,manifest["csv_sha256"],config.seq_len+config.pred_len,device)
    if guided or factor_prior:
        pilot.flow_dim=fit_arrays["condition"].shape[-1]
    bank_sha,bank_info=shared.save_residual_bank(output,fit_arrays,fit_record,channels,a0_sha,point_sha,
                                                resume=cli.resume,q_source=q_source)
    shared.write_json(output/"flow_input_audit.json",{"fit":fit_info,"val":val_info,"residual_bank":bank_info,
                "point_bundle_sha256":point_sha,"scope":"all point components frozen before Flow TRAIN labels",
                "f03_scope":f03_scope,"flow_anchor":flow_anchor,"flow_combination":shared.flow_combination(cli)})
    del fit_record
    flow_output=shared.flow_output_dir(output,cli)
    flows=shared.train_flow_modes(pilot,fit_arrays,val_arrays,a0_sha,point_sha,flow_output,device,residual_bank_sha=bank_sha)
    del fit_arrays
    test_record,test_arrays,test_info=collect("test",test_ids)
    flow_result=shared.flow_test(pilot,test_arrays,flows,a0_sha,point_sha,flow_output,device,residual_bank_sha=bank_sha)
    point_rows=shared.point_report_rows(bundles,variants,model,a0_sha,
        {"val":scaled["val"],"test":scaled["test"]},{"val":val_ids,"test":test_ids},
        {"val":val_record,"test":test_record},prefix,full,device,pilot,anchor_bundle=point_bundle)
    flow_rows=[]
    for mode,report in flow_result["modes"].items():
        for split in ("val","test"):
            s=report[split]
            if gaussian or guided or factor_prior:
                flow_rows.append(shared.probability_metrics_row(mode,split,s))
            else:
                flow_rows.append({"method":mode,"split":split,**{k:s[k] for k in ("CRPS","WIS","PICP_95","MPIW_95","point_MSE","point_MAE","rows")},
                    "samples_per_environment":s.get("samples_per_environment"),
                    "U_env_mean":s.get("uncertainty",{}).get("U_env_mean"),
                    "U_res_mean":s.get("uncertainty",{}).get("U_res_mean")})
    shared.save_csv(output/"point_metrics.csv",point_rows)
    shared.save_csv(output/"flow_metrics.csv",flow_rows)
    shared.save_point_variant_reports(output,bundles,point_rows,a0_sha,point_sha)
    if flow_output!=output:
        shared.save_csv(flow_output/"flow_metrics.csv",flow_rows)
        shared.write_json(flow_output/"metrics.json",{"flow_anchor":flow_anchor,"flow_combination":shared.flow_combination(cli),
                    "f03_scope":f03_scope,"point_bundle_sha256":point_sha,"residual_bank_sha256":bank_sha,
                    "flow":flow_result})
    shared.write_json(output/"metrics.json",{"A0_sha256":a0_sha,"point_bundle_sha256":point_sha,
        "residual_bank_sha256":bank_sha,"point":point_rows,"flow":flow_result,"test_identity":test_info,
        "f03_scope":f03_scope,"r3_training":r3_training,"flow_anchor":flow_anchor,"flow_combination":shared.flow_combination(cli),
        "TEST":"TSLib stride-one all windows, never used to select", "single_forward_holdout_not_multifold_oof":True})
    (output/"complete").write_text("complete\n",encoding="utf-8")
    print("Complete:",output,flush=True)
