"""Strict single-forward-holdout probability training for any supported A0 config.

Invoked by run_fpem --mode probability. An A0 trained on the complete TRAIN
cannot supply strictly out-of-sample TRAIN residuals. This runner therefore
fits a new prefix-only A0 (or resumes its exact checkpoint) and never replaces
the ordinary registry A0. All metrics are in standard TSLib TRAIN scale.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tools.fpem_tslib_data import config_args, datasets_and_loaders, read_json
from tools.fpem_identity_entropy_stages import (IdentityEntropyPredictor, prepare_environment,
                                               IDENTITY_TENSOR_EIIL_PROTOCOL,
                                               run_identity_entropy_stages)
from tools import run_fpem_colab_short_probability as shared
from tools.fpem_flow_evaluation import SOFT_MIXTURE_SAMPLING, GAUSSIAN_PRIOR_SAMPLING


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
    factor_conditioned=cli.flow_family=="factor_conditioned"
    pilot.flow_dim=64
    pilot.flow_modes=(["factor_conditioned"] if factor_conditioned else
                      (["gaussian_prior"] if gaussian else ["environment_mixture"]))
    pilot.flow_test_samples=cli.flow_samples; pilot.modulation_lambda=.75
    pilot.grad_clip=1.
    # Save immutable dataset and protocol identities before creating checkpoints.
    def serializable(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        return str(x)
    manifest_cli={k:v for k,v in vars(cli).items() if k!="resume"}
    if f03_scope=="head":
        for name in ("f03_scope","f03_full_batch_size","f03_full_alphas","f03_allow_mse_only"):
            manifest_cli.pop(name,None)
        if flow_anchor=="F03+R3":
            manifest_cli.pop("flow_anchor",None)
    if getattr(cli, "r3_weighting", "entropy") == "entropy":
        manifest_cli.pop("r3_weighting", None)
    if not gaussian and not factor_conditioned:
        manifest_cli.pop("flow_prior_variance_floor",None)
        manifest_cli.pop("save_flow_samples",None)
    elif factor_conditioned:
        manifest_cli.pop("flow_prior_variance_floor",None)
    manifest = json.loads(json.dumps({"protocol":"whole_point_system_forward_holdout_identity_tensor_v2",
        "environment_protocol":IDENTITY_TENSOR_EIIL_PROTOCOL,
        "source_csv":str(source_csv.resolve()),"csv_sha256":shared.sha256(source_csv),"case":str(key),
        "point_protocol":"identity_entropy","parts":parts,"prefix_scaler_rows":prefix_rows,
        "prefix_scaler":prefix,"TSLib_train_scaler":full,
        "model_config":vars(config), "config_file_sha256":shared.sha256(cli.a0_config),
        "cli":manifest_cli,
        "selection":("A0/F03 and gradient factors on early purged TRAIN; shared D/Flow on later purged TRAIN; VAL selects; TEST report only"
                    if factor_conditioned else
                    "A0/F03/R3 on purged inner TRAIN; Flow on standard VAL CRPS; TEST report only"),
        "Flow_sampling_protocol":("factor_conditioned_low_rank_gaussian_v1" if factor_conditioned else
                                  (GAUSSIAN_PRIOR_SAMPLING if gaussian else SOFT_MIXTURE_SAMPLING)),
        "residual_source":("later purged TRAIN, invariant F03 and factor predictor frozen before residual labels"
                           if factor_conditioned else
                           "later purged TRAIN, point model/router fixed before its first label"),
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
    if factor_conditioned:
        from tools.fpem_factorized_probability import run_factorized_probability
        return run_factorized_probability(
            cli, config=config, base=base, scaled=scaled, parts=parts,
            prefix=prefix, full=full, output=output, pilot=pilot,
            model=model, a0_sha=a0_sha, a0_info=a0_info,
            device=device, shared=shared,
        )
    point_file=output/"point_bundles.pt
    variants=tuple(dict.fromkeys((*cli.variants,flow_anchor)))
    if point_file.is_file():
        saved=shared.load_trusted(point_file)
        if saved["A0_sha256"]!=a0_sha or set(saved["bundles"])!=set(variants):
            raise ValueError("resumed point bundles do not match the fixed A0/variants")
        if saved.get("r3_weighting", "entropy") != getattr(cli, "r3_weighting", "entropy"):
            raise ValueError("point bundle uses a different R3 weighting rule")
        if saved.get("f03_scope","head")!=f03_scope:
            raise ValueError("point bundle uses a different F03 parameter scope")
        if saved.get("environment_protocol") != IDENTITY_TENSOR_EIIL_PROTOCOL:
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
        head={k:v.detach().cpu().clone() for k,v in model.core.head_linear.state_dict().items()}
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
            "environment_protocol":IDENTITY_TENSOR_EIIL_PROTOCOL,
            "r3_weighting":getattr(cli, "r3_weighting", "entropy"),"f03_scope":f03_scope},point_file)
        shared.write_json(output/"point_stage.json",{"A0_selection":a0_info,
            "point_bundle_sha256":shared.sha256(point_file),"selection":"purged_inner_TRAIN",
            "f03_scope":f03_scope})
        del fit,inner,q
    point_sha=shared.sha256(point_file)
    point_bundle=bundles[flow_anchor]
    def collect(split,indices,*,clone=None):
        record=shared.extract(model,scaled[split],indices,pilot,device,need_design=f03_scope=="head")
        record=shared.attach_replay(record,point_bundle,model,scaled[split],indices,device,pilot,model=clone)
        arrays,info=shared.flow_arrays_identity(record,point_bundle,a0_sha,prefix,full,
                                                channels,cli.flow_patch_len,device)
        return record,arrays,info
    flow_ids=np.arange(*parts["flow_fit"],cli.train_stride)
    val_ids=np.arange(len(base["val"])); test_ids=np.arange(len(base["test"]))
    clone=shared.replay_full_model(model,point_bundle)
    fit_record,fit_arrays,fit_info=collect("train",flow_ids,clone=clone)
    val_record,val_arrays,val_info=collect("val",val_ids,clone=clone)
    del clone
    bank_sha,bank_info=shared.save_residual_bank(output,fit_arrays,fit_record,channels,a0_sha,point_sha,resume=cli.resume)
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
            if gaussian:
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
        "f03_scope":f03_scope,"flow_anchor":flow_anchor,"flow_combination":shared.flow_combination(cli),
        "TEST":"TSLib stride-one all windows, never used to select", "single_forward_holdout_not_multifold_oof":True})
    (output/"complete").write_text("complete\n",encoding="utf-8")
    print("Complete:",output,flush=True)
