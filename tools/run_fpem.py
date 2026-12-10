#!/usr/bin/env python3
"""Unified TSLib-compatible FPEM point ablations and optional residual Flow.

Example: python tools/run_fpem.py --backbone PatchTST --dataset ETTh1
  --pred-len 96 --exog off --variants A0 F03 R3 R3+F03 R3trick shuffle
  --run-id paper_v2

Read exact existing A0/ablations from a server-local artifact_registry. New
training uses dataset-scale MSE and validation selection; legacy weights can
be replayed in their original coordinates and scored in the TSLib scale.
"""
from __future__ import annotations

import argparse
import os
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry

VARIANTS = ("A0", "F03", "R3", "R3+F03", "R3trick", "shuffle")
NAMES = {"A0": "A0", "F03": "F03", "R3": "R3",
         "R3+F03": "F03+R3_reverse", "R3trick": "R3_trick",
         "shuffle": "ablation_shuffled", "F03+R3": "F03+R3_forward_entropy"}
ALIASES = {"F03+R3": "R3+F03", "R3_TRICK": "R3trick", "R3(trick)": "R3trick"}


def variant_storage_name(variant,point_protocol):
    """Formal directory names identify enabled modules, not historical recipes."""
    return variant if point_protocol=="identity_entropy" else NAMES[variant]


def resolve_point_variant(registry,key,run_id,variant,point_protocol):
    preferred=variant_storage_name(variant,point_protocol)
    try:
        return registry.resolve_variant(key,run_id,preferred,require_ready=True)
    except FileNotFoundError:
        # Only explicit historical replay: do not republish under old names.
        historical=NAMES[variant]
        if historical==preferred: raise
        return registry.resolve_variant(key,run_id,historical,require_ready=True)


def parse_args(argv=None):
    from models.predictive_env.identity_tensor_eiil import DEFAULT_ENV_NUM
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--pred-len", type=int, required=True)
    p.add_argument("--exog", choices=("on","off"), default="off")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--run-id", required=True)
    p.add_argument("--registry", type=Path, default=ROOT/"results"/"artifact_registry")
    p.add_argument("--mode", choices=("train","test","flow","probability"), default="train",
                   help="probability: strict end-to-end prefix holdout for identity_entropy")
    p.add_argument("--resume", action="store_true", help="resume the strict probability pipeline at completed stages")
    p.add_argument("--point-protocol", choices=("legacy", "identity_entropy"), default="identity_entropy",
                   help="official full-output identity EIIL; legacy is historical replay only unless explicitly enabled")
    p.add_argument("--variants", nargs="+")
    p.add_argument("--source-run", help="read-only ablation run for --mode test")
    p.add_argument("--source-variant-run", nargs="+", default=[],
                   help="legacy variants stored in different runs, e.g. F03=old_full R3=old_full R3+F03=old_dual")
    p.add_argument("--a0-run", help="exact A0 run, default preferred")
    p.add_argument("--a0-sha256", help="explicit immutable A0 identity")
    p.add_argument("--a0-config", type=Path, help="original model config; required for a missing A0")
    p.add_argument("--train-missing-a0", action="store_true")
    p.add_argument("--publish-preferred", action="store_true",
                   help="explicitly set a newly trained A0 as the preferred version")
    p.add_argument("--dataset-root", type=Path, default=ROOT/"dataset")
    p.add_argument("--root-path", type=Path)
    p.add_argument("--data-path")
    p.add_argument("--periodic-mode", choices=("day","week","both","timeF"), default="both")
    p.add_argument("--gpu", type=int, default=0, help="-1 selects CPU")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--extract-batch-size", type=int, default=0)
    p.add_argument("--a0-epochs", type=int)
    p.add_argument("--a0-lr", type=float)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lradj", choices=("type1","type2","type3","cosine"), default="type1")
    p.add_argument("--inverse", action="store_true", help="TSLib inverse/physical metric space")
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--val-stride", type=int, default=1)
    p.add_argument("--selection-split", choices=("val","test"), default="val")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--head-lrs", default="0.00002,0.0001,0.0003,0.001")
    p.add_argument("--lambda-values", default="0.0001,0.01")
    p.add_argument("--f03-scope", choices=("full","head"), default=None,
                   help="full (formal default): train all forecast parameters of a clone initialized from selected A0; head is historical ablation")
    p.add_argument("--f03-full-batch-size",type=int,default=None,
                   help="exact second-order full-model batch; default min(A0 batch, stage batch, 8)")
    p.add_argument("--f03-full-alphas",default="0,0.1,0.25,0.5,1",
                   help="actual-forward safe interpolation grid for the full model (must include 0)")
    p.add_argument("--f03-allow-mse-only",action="store_true",
                   help="explicitly include a zero-invariance MSE-only control in the full F03 search")
    p.add_argument("--variation-lrs", default="0.0001,0.0003,0.001,0.003")
    p.add_argument("--router-lr", type=float, default=.01)
    p.add_argument("--router-epochs", type=int, default=30)
    p.add_argument("--eiil-steps", type=int, default=50)
    p.add_argument("--env-num", type=int, default=DEFAULT_ENV_NUM, help="shared EIIL, Router, F03/R3 and Flow environment count")
    p.add_argument("--eiil-lr", type=float, default=.1)
    p.add_argument("--eiil-balance", type=float, default=1.)
    p.add_argument("--r3-entropy-lambdas", default="0.1,1")
    p.add_argument("--r3-weighting", choices=("entropy","collision","concentration"), default=None,
                   help="collision (default): q²; concentration: normalized collision mass times q; entropy: historical objective")
    p.add_argument("--feature-storage", choices=("memory","mmap"), default="mmap",
                   help="temporary features; never retained as experiment NPZ")
    p.add_argument("--scratch-dir", type=Path,
                   help="large local temporary feature volume if required")
    p.add_argument("--metrics-only", action="store_true",
                   help="skip saving large pred.npy/true.npy, retain all metrics")
    p.add_argument("--visuals", action="store_true", help="write standard TSLib TEST preview PDFs")
    p.add_argument("--flow-input-dir", type=Path,
                   help="validated whole-point-system OOF exports (see docs/soft_environment_flow.md)")
    p.add_argument("--flow-anchor",choices=("A0","F03","R3","F03+R3"),default="F03+R3",
                   help="probability module combination; Flow, F03+Flow, R3+Flow or F03+R3+Flow")
    p.add_argument("--flow-family", choices=("softenv","complementary","environment_mixture","environment_gaussian_prior","factor_conditioned"), default=None)
    # Optional shared-gradient-factor path; ignored by the historical default modes.
    p.add_argument("--factor-dim", type=int, default=8)
    p.add_argument("--factor-hidden", type=int, default=128)
    p.add_argument("--factor-epochs", type=int, default=100)
    p.add_argument("--factor-lr", type=float, default=0.001)
    p.add_argument("--factor-weight-decay", type=float, default=1e-4)
    p.add_argument("--factor-batch-size", type=int, default=256)
    p.add_argument("--factor-ridge-alphas", default="0,0.01,0.1,1")
    p.add_argument("--factor-pca-chunk-size", type=int, default=128)
    p.add_argument("--factor-pca-oversample", type=int, default=8)
    p.add_argument("--factor-pca-power-iterations", type=int, default=2)
    p.add_argument("--factor-flow-dim", type=int, default=64)
    p.add_argument("--factor-flow-hidden", type=int, default=64)
    p.add_argument("--factor-flow-sigma0", type=float, default=0.1)
    p.add_argument("--flow-modes", nargs="+")
    p.add_argument("--flow-lrs", nargs="+", type=float, default=[.0001,.0003])
    p.add_argument("--flow-epochs", type=int, default=5)
    p.add_argument("--flow-samples", type=int, default=100, help="Gaussian-prior needs exactly 100 total TEST draws; old environment_mixture uses M per environment")
    p.add_argument("--flow-steps", type=int, default=12)
    p.add_argument("--flow-val-samples", type=int, default=16, help="VAL draws (total for Gaussian-prior, per environment for previous environment_mixture)")
    p.add_argument("--flow-batch-size", type=int, default=16)
    p.add_argument("--flow-patch-len", type=int, default=16)
    p.add_argument("--flow-chunk-size", type=int, default=8)
    p.add_argument("--flow-prior-variance-floor", type=float, default=1e-6)
    p.add_argument("--save-flow-samples",action="store_true",help="save [N,100,H,C] TEST draws for Gaussian-prior Flow")
    a = p.parse_args(argv)
    if a.f03_scope is None:
        a.f03_scope="full" if a.point_protocol=="identity_entropy" else "head"
    if a.r3_weighting is None:
        a.r3_weighting="collision" if a.point_protocol=="identity_entropy" else "entropy"
    if a.f03_full_batch_size is not None and a.f03_full_batch_size<1:
        p.error("--f03-full-batch-size must be positive")
    if a.point_protocol=="legacy" and a.f03_scope!="head":
        p.error("historical legacy workflow supports head-only F03")
    if a.env_num < 2:
        p.error("--env-num must be at least 2")
    if a.point_protocol == "legacy" and a.mode == "train" and os.environ.get("FPEM_ALLOW_LEGACY_EIIL") != "1":
        p.error("legacy training is historical only; use the default full-output identity EIIL or explicitly set FPEM_ALLOW_LEGACY_EIIL=1")
    if a.point_protocol == "legacy" and a.env_num != DEFAULT_ENV_NUM:
        p.error("historical legacy path uses fixed K=3")
    if a.r3_weighting!="entropy" and a.point_protocol!="identity_entropy":
        p.error("probability-weighted R3 requires --point-protocol identity_entropy")
    variants = VARIANTS
    aliases = dict(ALIASES)
    if a.point_protocol == "identity_entropy":
        variants = tuple("F03+R3" if v == "R3+F03" else v for v in VARIANTS)
        aliases.update({"R3+F03":"F03+R3", "F03+R3":"F03+R3"})
    default_variants = (("A0","F03","R3","F03+R3") if a.flow_anchor=="F03+R3"
                        else tuple(dict.fromkeys(("A0",a.flow_anchor)))) if a.mode=="probability" else variants
    values = [item for item_group in (a.variants or default_variants) for item in item_group.split(",")]
    a.variants = tuple(dict.fromkeys(aliases.get(item, item) for item in values))
    if not a.variants or any(item not in variants for item in a.variants):
        p.error(f"--variants must select from {variants}")
    try:
        sources = dict(item.split("=",1) for item in a.source_variant_run)
    except ValueError:
        p.error("--source-variant-run requires Variant=run_id entries")
    a.source_variant_run = {aliases.get(k,k):v for k,v in sources.items()}
    if a.mode == "test" and any(name!="A0" and not
            (a.source_variant_run.get(name) or a.source_run) for name in a.variants):
        p.error("--mode test with downstream heads requires --source-run or --source-variant-run")
    if a.mode == "flow" and not a.flow_input_dir:
        p.error("--mode flow requires --flow-input-dir")
    if a.mode=="flow" and a.flow_anchor!="F03+R3":
        p.error("external OOF export mode uses its fixed F03+R3 point system; use --mode probability for other anchors")
    if a.flow_input_dir and a.mode != "flow":
        p.error("use --mode flow for a fixed point system and independent OOF residual fitting")
    if a.mode == "probability":
        if a.point_protocol != "identity_entropy" or not a.a0_config:
            p.error("--mode probability requires --point-protocol identity_entropy and --a0-config")
        if a.selection_split != "val" or a.inverse or a.a0_run or a.a0_sha256:
            p.error("probability mode uses a fresh prefix-only A0, inner TRAIN/VAL selection and dataset-standardized units")
        if a.flow_family is None:
            a.flow_family = "environment_mixture" if a.flow_modes==["environment_mixture"] else "environment_gaussian_prior"
        if a.flow_family not in ("environment_mixture","environment_gaussian_prior","factor_conditioned"):
            p.error("strict probability mode supports environment_gaussian_prior, environment_mixture, or factor_conditioned")
        selected_mode=("factor_conditioned" if a.flow_family=="factor_conditioned" else
                       ("gaussian_prior" if a.flow_family=="environment_gaussian_prior" else "environment_mixture"))
        if a.flow_modes and a.flow_modes != [selected_mode]:
            p.error("probability mode requires a single matching Flow mode")
        if a.flow_family=="factor_conditioned":
            if a.f03_scope!="full" or a.selection_split!="val":
                p.error("factor_conditioned requires full-model F03 and VAL selection")
            if a.flow_anchor not in ("F03","F03+R3"):
                p.error("factor_conditioned uses F03 as its invariant anchor; set --flow-anchor F03")
            a.flow_anchor="F03"
            a.variants=("F03",)
            if a.resume:
                p.error("factor_conditioned currently requires a fresh run-id; resume is not enabled")
            if a.flow_samples!=100 or a.flow_val_samples<2:
                p.error("factor_conditioned requires exactly 100 TEST samples and at least 2 VAL samples")
            if (min(a.factor_dim,a.factor_hidden,a.factor_epochs,a.factor_batch_size,
                    a.factor_pca_chunk_size,a.factor_flow_dim,a.factor_flow_hidden,
                    a.flow_epochs,a.flow_steps,a.flow_patch_len,a.flow_batch_size,
                    a.flow_chunk_size)<1 or a.factor_pca_oversample<0
                    or a.factor_pca_power_iterations<0
                    or not math.isfinite(a.factor_lr) or a.factor_lr<=0
                    or not math.isfinite(a.factor_weight_decay) or a.factor_weight_decay<0
                    or not math.isfinite(a.factor_flow_sigma0) or a.factor_flow_sigma0<=0
                    or any((not math.isfinite(lr)) or lr<=0 for lr in a.flow_lrs)):
                p.error("invalid factor or factor-conditioned Flow configuration")
            try:
                ridge_values=[float(x) for x in a.factor_ridge_alphas.split(",")]
            except ValueError:
                p.error("--factor-ridge-alphas must be comma-separated nonnegative values")
            if not ridge_values or any((not math.isfinite(x)) or x<0 for x in ridge_values):
                p.error("--factor-ridge-alphas must be comma-separated nonnegative values")
        if min(a.flow_val_samples,a.flow_samples)<2 or min(a.flow_epochs,a.flow_steps,a.flow_patch_len,a.flow_batch_size,a.flow_chunk_size)<1 or any(lr<=0 for lr in a.flow_lrs):
            p.error("invalid probability training or sampling configuration")
    elif a.resume:
        p.error("--resume is only supported by --mode probability")
    if a.flow_family=="factor_conditioned" and a.mode!="probability":
        p.error("--flow-family factor_conditioned is only available with --mode probability")
    if a.flow_family is None:
        a.flow_family="environment_gaussian_prior" if a.point_protocol=="identity_entropy" else "complementary"
    if a.flow_family=="environment_gaussian_prior":
        import math
        if a.flow_samples!=100 or a.flow_val_samples<2:
            p.error("Gaussian-prior Flow requires exactly 100 total TEST samples and at least 2 VAL samples")
        if not math.isfinite(a.flow_prior_variance_floor) or a.flow_prior_variance_floor<=0:
            p.error("Gaussian prior variance floor must be positive and finite")
    elif a.save_flow_samples and not (a.mode=="probability" and a.flow_family=="factor_conditioned"):
        p.error("--save-flow-samples is only supported by environment_gaussian_prior or factor_conditioned")
    if min(a.train_stride,a.val_stride,a.epochs,a.batch_size,a.router_epochs) < 1:
        p.error("strides, epoch counts and batch size must be positive")
    if a.gpu < -1:
        p.error("--gpu must be -1 or a CUDA device index")
    if a.eiil_steps<1 or a.eiil_lr<=0 or a.eiil_balance<0:
        p.error("EIIL requires positive steps/LR and nonnegative balance weight")
    if any(v in ("preferred", ".", "..") for v in (a.run_id,)):
        p.error("invalid new run-id")
    return a


def jsonable(value):
    """Keep strict JSON (TSLib MAPE/MSPE can legitimately be nonfinite)."""
    import math
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple,list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value,float) and not math.isfinite(value):
        return str(value)
    if hasattr(value,"tolist"):
        return jsonable(value.tolist())
    if hasattr(value,"item"):
        return jsonable(value.item())
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2,
                                    ensure_ascii=False, sort_keys=True), encoding="utf-8")


def a0_for_run(cli, registry, key, device, bound_sha=None):
    import torch
    from tools.fpem_tslib_data import config_args, load_a0, read_json, train_a0, datasets_and_loaders
    from tools.run_predictive_env_iv_patchtst import file_sha256
    from utils.fpem_evaluation import test_forecaster
    if bound_sha and cli.a0_sha256 and bound_sha != cli.a0_sha256:
        raise ValueError("requested A0 SHA differs from the archived ablation")
    sha = bound_sha or cli.a0_sha256
    try:
        found = registry.resolve_a0(key, run_id=cli.a0_run, sha256=sha)
    except FileNotFoundError:
        if not cli.train_missing_a0 or sha or cli.mode == "test" or not cli.a0_config:
            raise
        # Missing A0 only: obey original architecture settings; do not guess.
        args = config_args(read_json(cli.a0_config), key, cli)
        with tempfile.TemporaryDirectory(prefix="fpem_a0_", dir=cli.scratch_dir) as temp:
            model = train_a0(args, device, temp)
            payload = {"format":"fpem_tslib_a0_v1",
                       "arm":"token" if args.exog_enabled else "baseline",
                       "model_config":vars(args),
                       "state_dict":{k:v.detach().cpu() for k,v in model.core.state_dict().items()}}
            protocol = {"periodic_mode":args.periodic_mode,
                        "fusion_gate_init":args.exog_gate_init,
                        "training":"TSLib Exp_Long_Term_Forecast.train",
                        "selection":"VAL early stopping",
                        "csv_sha256":file_sha256(Path(args.root_path)/args.data_path)}
            dest_id = cli.a0_run or cli.run_id
            def writer(path):
                torch.save(payload,path)
                scores={}
                for split in ("val","test"):
                    base,_,loader=datasets_and_loaders(args,split)
                    result=test_forecaster(model,loader,base,args,device,
                        output_dir=path.parent/split,save_predictions=False,
                        setting=f"A0/{key.dataset}/{split}")
                    scores[split]={k:v for k,v in result.items() if not k.endswith("_path")}
                write_json(path.parent/"metrics.json",scores)
            found = registry.publish_a0(key, dest_id, writer,
                    metadata={"protocol":protocol,"model_config":vars(args)},
                    make_preferred=cli.publish_preferred or not registry.preferred_a0_path(key).exists())
        return found, model, args
    # Old preferred entries sometimes contain only the checkpoint/provenance;
    # resolve the immutable version so the adjacent archived config is available.
    if found.checkpoint.parent.name == "preferred" and found.provenance.get("run"):
        candidate = registry.a0_dir(key, found.provenance["run"]) / "checkpoint.pt"
        if candidate.is_file():
            found = registry.resolve_a0(key, run_id=found.provenance["run"], sha256=found.sha256)
    model,args = load_a0(found.checkpoint, found.provenance, key, cli, device)
    return found,model,args


def find_teacher(registry, key, a0, cli, ids, data_signature=None):
    """Historical cache reader; the formal path must use the paired environment registry."""
    if getattr(cli,"point_protocol","identity_entropy") != "legacy" or os.environ.get("FPEM_ALLOW_LEGACY_EIIL") != "1":
        raise ValueError("legacy teacher lookup is disabled for formal EIIL; use prepare_environment")
    import numpy as np
    from tools.fpem_tslib_data import read_json
    from tools.run_predictive_env_iv_patchtst import file_sha256
    branch = registry.experiment_dir(key, cli.run_id).parent
    algorithm = "legacy"
    for meta_path in sorted(branch.glob("*/metadata/features.json")):
        meta = read_json(meta_path)
        q = meta_path.parent / "teacher_q.npz"
        if (meta.get("point_protocol", "legacy") != algorithm or
            meta.get("A0_sha256") != a0.sha256 or
            meta.get("strides",{}).get("train") != cli.train_stride or not q.is_file()
            or not meta.get("q_sha256") or file_sha256(q) != meta["q_sha256"]):
            continue
        with np.load(q,allow_pickle=False) as source:
            if np.array_equal(source["sample_id"], ids):
                return q
    return None


def legacy_bundle(registry, record, variant, args):
    """Decode the old separate head/R3/router checkpoint layout for TEST only."""
    import torch
    import numpy as np
    from tools.fpem_tslib_data import datasets_and_loaders, read_json, load_trusted_checkpoint
    dependencies = record.provenance.get("dependencies",{})
    def dependency(name):
        value = next((v for k,v in dependencies.items() if k.lower()==name.lower()),None)
        if value is None:
            raise ValueError(f"legacy {variant} checkpoint is missing {name}")
        from tools.run_predictive_env_iv_patchtst import file_sha256
        entry=next(k for k in dependencies if k.lower()==name.lower())
        expected=(record.provenance.get("dependency_sha256") or {}).get(entry)
        candidates=[record.checkpoint.parent/"dependencies"/f"{entry}.pt"]
        for stored in ((record.provenance.get("dependency_copies") or {}).get(entry),value):
            if stored:
                try:
                    candidates.append(registry.localize(stored))
                except FileNotFoundError:
                    pass
        for candidate in candidates:
            if candidate.is_file() and (expected is None or file_sha256(candidate)==expected):
                return load_trusted_checkpoint(candidate)
        raise ValueError(f"legacy {variant} dependency {name} is absent or has wrong hash")
    primary = load_trusted_checkpoint(record.checkpoint)
    if primary.get("schema") in ("fpem_ablation_stage_v1", "fpem_identity_entropy_v1"):
        if primary["variant"] != variant:
            raise ValueError("checkpoint variant mismatch")
        return primary
    if variant == "F03":
        components = {"head":primary}
    elif variant == "R3":
        components = {"r3":primary,"router":dependency("router")}
    elif variant == "R3trick":
        components = {"r3_trick":primary,"router":dependency("router")}
    elif variant == "R3+F03":
        components = {"head_after_r3":primary,"frozen_r3":dependency("R3"),
                      "router":dependency("router")}
    else:
        raise ValueError("old shuffle needs an explicitly matching reverse-stage bundle")
    meta_path = record.checkpoint.parent.parent / "metadata" / "features.json"
    if not meta_path.is_file():
        raise ValueError("legacy checkpoint lacks the historical scale/stride provenance")
    meta = read_json(meta_path)
    stride = int(meta["strides"]["train"])
    if stride < 1 or meta["A0_sha256"] != record.provenance["A0_sha256"]:
        raise ValueError("legacy normalization provenance mismatch")
    train,_,_ = datasets_and_loaders(args,"train")
    # Exact old TRAIN-only floor: median history SD per channel * .25, >= .01.
    starts = np.arange(0,len(train),stride)
    sd=[]
    for offset in range(0,len(starts),128):
        x=np.stack([train.data_x[i:i+args.seq_len] for i in starts[offset:offset+128]])
        sd.append(torch.from_numpy(x).float().var(1,unbiased=False).add(1e-5).sqrt())
    floor=torch.cat(sd).median(0).values.mul(.25).clamp_min(.01)
    return {"schema":"fpem_ablation_stage_v1","variant":variant,
            "A0_sha256":record.provenance["A0_sha256"],"components":components,
            "legacy_floor":floor,"coordinate_system":"legacy_history_normalized",
            "provenance":{"source_checkpoint_sha256":record.sha256,
                          "original_selection":record.provenance.get("selection"),
                          "original_train_stride":stride},
            "selection":{}}


def point_wrapper(a0_model, bundle, a0_sha, device):
    import torch
    from torch import nn
    from tools.run_fpem_dppm_g1_r3_full import history_key
    from tools.fpem_ablation_stages import BundlePredictor
    from tools.fpem_identity_entropy_stages import IdentityEntropyPredictor

    class PointReplay(nn.Module):
        def __init__(self):
            super().__init__()
            self.a0 = a0_model
            cls = IdentityEntropyPredictor if bundle.get("schema") == "fpem_identity_entropy_v1" else BundlePredictor
            self.predictor = cls(bundle,a0_sha256=a0_sha,device=device)
            self.full_f03=None
            if "full_model" in bundle.get("components",{}):
                from tools.fpem_full_model_f03 import load_full_f03
                self.full_f03=load_full_f03(a0_model,bundle["components"]["full_model"])
                # The full F03 is the predictor, not a second branch on top of A0.
                # Its normalization shift, like A0, is computed only from x.
                self.a0=None
            floor=bundle.get("legacy_floor")
            self.register_buffer("floor", torch.as_tensor(floor).float().reshape(1,1,-1)
                                 if floor is not None else None)

        def forward(self,x,x_mark=None,x_dec=None,y_mark=None):
            def array(value): return value.detach().float().cpu().numpy()
            if self.full_f03 is not None:
                b,_,c=x.shape
                mean=x.mean(1,keepdim=True).detach()  # exactly Model.encode's A0 shift
                full=self.full_f03(x,x_mark,x_dec,y_mark)
                data={"key":array(history_key(x,64).reshape(b*c,64)),
                      "f03":array((full-mean).transpose(1,2).reshape(b*c,-1))}
                prediction=self.predictor.predict(data)
                return torch.as_tensor(prediction,device=x.device,dtype=x.dtype).reshape(b,c,-1).transpose(1,2)+mean
            a0=self.a0
            hidden,mean,std=a0.core.encode(x,exog=x_mark if a0.exog_enabled else None)
            b,c=hidden.shape[:2]
            h=a0.core.head_flatten(hidden.permute(0,1,3,2))
            centered=a0.core.head_linear(h).transpose(1,2)*std
            scaling=std.clamp_min(self.floor) if self.floor is not None else torch.ones_like(std)
            if bundle["variant"]=="A0":
                return centered+mean
            data={"design":array(h.reshape(b*c,-1)),
                  "key":array(history_key(x,64).reshape(b*c,64)),
                  "a0":array((centered/scaling).transpose(1,2).reshape(b*c,-1)),
                  "ratio":array((std/scaling).transpose(1,2).reshape(b*c,1))}
            prediction=self.predictor.predict(data)
            y=torch.as_tensor(prediction,device=x.device,dtype=x.dtype).reshape(b,c,-1).transpose(1,2)
            return y*scaling+mean
    return PointReplay().to(device).eval().requires_grad_(False)


def publish_point(cli,registry,key,run_id,a0,model,args,bundle,device):
    import torch
    from tools.fpem_tslib_data import datasets_and_loaders
    from utils.fpem_evaluation import test_forecaster
    variant=bundle["variant"]; reports={}
    replay=model if variant=="A0" else point_wrapper(model,bundle,a0.sha256,device)
    def writer(checkpoint):
        torch.save(bundle,checkpoint)
        for split in ("val","test"):
            base,_,loader=datasets_and_loaders(args,split)
            # VAL scores here are an independent full-window report even when
            # selection used a subsampled VAL. TEST must always be stride one.
            result=test_forecaster(replay,loader,base,args,device,
                 output_dir=checkpoint.parent/split,save_predictions=(split=="test" and not cli.metrics_only),
                 visual_dir=checkpoint.parent/"test_results" if split=="test" and cli.visuals else None,
                 setting=f"{key.dataset}/{variant}/{split}")
            if result["rows"] != len(base):
                raise ValueError(f"{split} did not evaluate every TSLib window")
            reports[split]={k:v for k,v in result.items() if not k.endswith("_path")}
        reports["metric_space"]="physical" if args.inverse else "dataset_standardized"
        reports["test_stride"]=1
        if bundle.get("schema")=="fpem_identity_entropy_v1":
            reports["r3_weighting"]=bundle.get("r3_weighting",bundle.get("provenance",{}).get("r3_weighting","entropy"))
            reports["f03_scope"]=bundle.get("f03_scope","head")
            reports["environment_protocol"]=bundle.get("provenance",{}).get("environment_protocol","historical_identity_v1")
            reports["environment_artifact"]=bundle.get("provenance",{}).get("environment_artifact")
        # root files mirror TSLib's familiar standard test output; no duplicate prediction files.
        import shutil
        for name in ("metrics.npy","metrics.txt"):
            shutil.copyfile(checkpoint.parent/"test"/name,checkpoint.parent/name)
        write_json(checkpoint.parent/"metrics.json",reports)
    artifact=registry.publish_variant(key,run_id,variant_storage_name(variant,cli.point_protocol),writer,
        a0_checkpoint=a0.checkpoint,a0_sha256=a0.sha256,inference_ready=True,
        extra={"variant":variant,"metric_space":"physical" if args.inverse else "dataset_standardized",
               "training_coordinates":bundle.get("coordinate_system","centered_dataset_scale"),
               "selection_protocol":bundle.get("provenance",{}).get("selection_protocol"),
               "point_protocol":bundle.get("provenance",{}).get("point_protocol","legacy"),
               "environment_protocol":bundle.get("provenance",{}).get("environment_protocol"),
               "environment_artifact":bundle.get("provenance",{}).get("environment_artifact"),
               "teacher_sha256":bundle.get("provenance",{}).get("teacher_sha256"),
               "router_sha256":bundle.get("provenance",{}).get("router_sha256"),
               "env_num":bundle.get("env_num"),
               "f03_scope":bundle.get("f03_scope","head") if bundle.get("schema")=="fpem_identity_entropy_v1" else None,
               "r3_weighting":bundle.get("r3_weighting",bundle.get("provenance",{}).get("r3_weighting","entropy")) if bundle.get("schema")=="fpem_identity_entropy_v1" else "legacy",
               "selected":jsonable(bundle.get("selection",{}))})
    return {"variant":variant,"checkpoint":str(artifact.checkpoint),"sha256":artifact.sha256,
            **reports}


def run_points(cli,registry,key,device):
    import gc
    import numpy as np
    from tools.fpem_tslib_data import extract_split, teacher_from_train, HistoryCalendarDataset
    from tools.fpem_ablation_stages import run_stages,bundle_from_result
    from tools.fpem_identity_entropy_stages import prepare_environment, run_identity_entropy_stages
    from tools.run_predictive_env_iv_patchtst import file_sha256
    import torch
    sources={}
    if cli.mode=="test":
        for name in cli.variants:
            if name!="A0":
                sources[name]=resolve_point_variant(registry,key,cli.source_variant_run.get(name,cli.source_run),
                                                      name,cli.point_protocol)
        hashes={r.provenance.get("A0_sha256") for r in sources.values()}
        if len(hashes)>1 or (hashes and None in hashes):
            raise ValueError("source ablations do not bind to a single exact A0")
        bound_sha=next(iter(hashes),None)
    else:
        bound_sha=None
    a0,model,args=a0_for_run(cli,registry,key,device,bound_sha)
    if cli.f03_scope=="full" and cli.f03_full_batch_size is None:
        cli.f03_full_batch_size=min(8,int(cli.batch_size),int(args.batch_size))
    output=registry.experiment_dir(key,cli.run_id)
    output.mkdir(parents=True,exist_ok=False)
    metadata=output/"metadata"; metadata.mkdir()
    write_json(metadata/"run_config.json",{**vars(cli),"a0_sha256":a0.sha256,
                "a0_checkpoint":str(a0.checkpoint),"model_config":vars(args),
                "test_stride":1,"prediction_units":"physical" if cli.inverse else "dataset_standardized"})
    bundles={}
    if cli.mode=="test":
        for name,source in sources.items():
            bundles[name]=legacy_bundle(registry,source,name,args)
            if (bundles[name].get("schema") == "fpem_identity_entropy_v1") != (cli.point_protocol == "identity_entropy"):
                raise ValueError("source point protocol differs; use the matching --point-protocol")
            if cli.point_protocol == "identity_entropy":
                from models.predictive_env.identity_tensor_eiil import DEFAULT_ENV_NUM
                if int(bundles[name].get("env_num",DEFAULT_ENV_NUM)) != cli.env_num:
                    raise ValueError("source point bundle K differs; use its --env-num")
    elif any(name!="A0" for name in cli.variants):
        # Keep one selected checkpoint per stage. Temporary arrays are removed
        # after packing all selected components. Never save a huge features.npz.
        with tempfile.TemporaryDirectory(prefix="fpem_features_",dir=cli.scratch_dir) as temporary:
            scratch=temporary if cli.feature_storage=="mmap" else None
            # Only the frozen A0 TRAIN record is available when fitting/reusing Q + Router.
            if any(parameter.requires_grad for parameter in model.parameters()):
                raise RuntimeError("A0 must be frozen before environment discovery")
            data={}; bases={}; router_payload=None
            design=cli.point_protocol=="legacy" or cli.f03_scope=="head"
            data["A"],train_base,teacher_raw=extract_split(model,args,"train",device,cli.train_stride,True,scratch,need_design=design)
            bases["A"]=train_base
            train_ids=data["A"]["start"][::args.enc_in]
            data_signature={"csv_sha256":file_sha256(Path(args.root_path)/args.data_path),"seq_len":args.seq_len,"channels":args.enc_in}
            ids=train_ids
            if cli.point_protocol == "identity_entropy":
                scaler=train_base.scaler
                q,router_payload,q_meta=prepare_environment(registry.root,key,data["A"],args,cli,
                    a0_sha256=a0.sha256,data_sha256=data_signature["csv_sha256"],
                    normalization={"type":"TSLib_full_TRAIN_standardized",
                        "mean":np.asarray(scaler.mean_).tolist(),"scale":np.asarray(scaler.scale_).tolist()},
                    train_scope={"type":"full_TRAIN","total_windows":len(train_base),"stride":cli.train_stride})
                teacher=q
                q_sha=q_meta["q_sha256"]
            else:
                old_q=find_teacher(registry,key,a0,cli,train_ids,data_signature)
                teacher,q,ids,q_meta=teacher_from_train(cli,teacher_raw,data["A"],args.enc_in,source_q=old_q)
                np.savez_compressed(metadata/"teacher_q.npz",sample_id=ids,q=q)
                q_sha=file_sha256(metadata/"teacher_q.npz")
            write_json(metadata/"teacher_q.json",q_meta)
            # Load report/selection data after discovery, never pass them to the teacher or Router fitter.
            for split,space,stride in (("val","val",cli.val_stride),("test","test",1)):
                data[space],bases[space],_=extract_split(model,args,split,device,stride,True,scratch,need_design=design)
            meta={"A0_sha256":a0.sha256,"q_sha256":q_sha,
                  "environment_artifact":q_meta.get("artifact_dir"),"router_sha256":q_meta.get("router_sha256"),
                  "dataset":key.dataset,"backbone":key.backbone,"horizon":key.horizon,
                  "seed":key.seed,"strides":{"train":cli.train_stride,"val":cli.val_stride,"test":1},
                  "normalization":"centered_dataset_scale","features_persisted":False,
                  "point_protocol":cli.point_protocol,
                  "data_signature":data_signature,
                  "teacher_config":{"steps":cli.eiil_steps,"lr":cli.eiil_lr,"balance_weight":cli.eiil_balance,"seed":cli.seed,"env_num":cli.env_num} if cli.point_protocol=="identity_entropy" else None}
            write_json(metadata/"features.json",meta)
            cli.output=output
            cli.case_key=f"{key.backbone}/{key.dataset}/pred_{key.horizon}/{key.exog}/seed_{key.seed}"
            cli.full_train=True
            cli.test_stride=1
            cli.require_cuda=cli.gpu>=0
            head={k:v.detach().cpu() for k,v in model.core.head_linear.state_dict().items()}
            if cli.point_protocol=="identity_entropy":
                full_context=None
                if cli.f03_scope=="full":
                    full_context={"a0_model":model,"scratch":scratch,
                         "datasets":{space:HistoryCalendarDataset(bases[space],args,split) for space,split in (("A","train"),("val","val"),("test","test"))},
                         "sample_ids":{space:np.asarray(data[space]["start"])[::args.enc_in] for space in ("A","val","test")}}
                bundles=run_identity_entropy_stages(cli,data,meta,head,teacher,args.enc_in,
                                       [v for v in cli.variants if v!="A0"],router_payload=router_payload,full_context=full_context)
            else:
                results=run_stages(cli,data,meta,head,{"A":teacher},
                                   [v for v in cli.variants if v!="A0"])
                bundles={name:bundle_from_result(name,value) for name,value in results.items()}
                del results
            del data,teacher_raw,teacher
            gc.collect()
    if "A0" in cli.variants:
        bundles["A0"]={"schema":"fpem_ablation_stage_v1","variant":"A0",
                       "A0_sha256":a0.sha256,"components":{},"selection":{},
                       "provenance":{"source":"frozen A0"}}
    reports={}
    for name in cli.variants:
        reports[name]=publish_point(cli,registry,key,cli.run_id,a0,model,args,bundles[name],device)
        write_json(metadata/"summary.json",reports)
        print(json.dumps(jsonable(reports[name]),ensure_ascii=False),flush=True)
    (output/"complete").write_text("complete\n",encoding="utf-8")


def run_flow(cli,registry,key,device):
    """Optional probability branch; require already cross-fitted point exports.

    No fake TRAIN OOF targets are derived from the in-sample point predictions.
    This separate mode reuses the existing production Flow trainer and its
    shared evaluation, while enforcing full TSLib TEST coverage and units.
    """
    import numpy as np
    import torch
    from tools import run_fpem_soft_environment_flow as flow
    from tools.fpem_tslib_data import datasets_and_loaders
    from utils.fpem_evaluation import prepare_forecast_batch
    splits,dimensions,provenance=flow.load_exports(cli.flow_input_dir,
                                                  require_full_test=True,family=cli.flow_family)
    if cli.point_protocol=="identity_entropy":
        export_model=provenance["manifest"].get("point_system",{})
        # Historical OOF exports lacked these fields and used head/entropy.
        if (export_model.get("f03_scope","head")!=cli.f03_scope or
                export_model.get("r3_weighting","entropy")!=cli.r3_weighting):
            raise ValueError("external OOF export F03/R3 configuration differs; supply a matching export or explicitly select the historical head/entropy options")
    frozen=provenance["splits"]["test"]["folds"][0]["components"]
    a0,_,args=a0_for_run(cli,registry,key,device,frozen["A0"]["sha256"])
    if dimensions["pred_len"]!=args.pred_len or dimensions["channels"]!=args.enc_in:
        raise ValueError("Flow exports differ from the requested TSLib task")
    if cli.point_protocol=="identity_entropy" and dimensions["environments"]!=cli.env_num:
        raise ValueError("Flow export K differs from --env-num")
    units="physical" if cli.inverse else "dataset_standardized"
    if provenance["manifest"]["prediction_units"]!=units:
        raise ValueError("Flow exports do not use the requested TSLib metric units")
    base,_,loader=datasets_and_loaders(args,"test")
    if splits["test"].size!=len(base):
        raise ValueError("Flow requires every TSLib TEST window (stride=1)")
    cursor=0
    for _,y,_,_ in loader:
        target=y[:,-args.pred_len:].float().numpy()
        _,true,_=prepare_forecast_batch(target,target,base,pred_len=args.pred_len,
                                        features=args.features,inverse=args.inverse)
        if not np.allclose(true,splits["test"].arrays["truth"][cursor:cursor+len(true)],
                           rtol=1e-5,atol=1e-6):
            raise ValueError("Flow TEST labels/order differ from TSLib")
        cursor+=len(true)
    output=registry.experiment_dir(key,cli.run_id)
    output.mkdir(parents=True,exist_ok=False)
    flow_args=["--input-dir",str(cli.flow_input_dir),"--output-dir",str(output/"flow_training"),
               "--family",cli.flow_family,"--seed",str(cli.seed),"--device",str(device),
               "--epochs",str(cli.flow_epochs),"--lrs",*map(str,cli.flow_lrs),
               "--samples",str(cli.flow_samples),"--steps",str(cli.flow_steps),"--require-full-test"]
    if cli.flow_modes: flow_args+=["--modes",*cli.flow_modes]
    if cli.flow_family in ("environment_mixture","environment_gaussian_prior"):
        flow_args += ["--batch-size",str(cli.flow_batch_size),"--chunk-size",str(cli.flow_chunk_size)]
    if cli.flow_family=="environment_gaussian_prior":
        flow_args += ["--val-samples",str(cli.flow_val_samples),"--prior-variance-floor",str(cli.flow_prior_variance_floor)]
        if cli.save_flow_samples: flow_args += ["--save-samples"]
    flow.main(flow_args)
    for mode_dir in (output/"flow_training").iterdir():
        source=mode_dir/"best.pt"
        if not source.is_file(): continue
        def writer(path, src=source, metrics=mode_dir/"metrics.json",diagnostics=mode_dir/"test_uncertainty.csv",
                   prior_meta=output/"flow_training"/"prior_metadata.json"):
            import shutil
            shutil.copyfile(src,path)
            shutil.copyfile(metrics,path.parent/"metrics.json")
            if diagnostics.is_file():
                shutil.copyfile(diagnostics,path.parent/"test_uncertainty.csv")
            if prior_meta.is_file() and cli.flow_family=="environment_gaussian_prior":
                shutil.copyfile(prior_meta,path.parent/"prior_metadata.json")
        name=("F03+R3+Flow" if cli.point_protocol=="identity_entropy" and cli.flow_family=="environment_gaussian_prior"
              else ("F03+R3+Flow_" if cli.point_protocol=="identity_entropy" else "Flow_")+mode_dir.name)
        registry.publish_variant(key,cli.run_id,name,writer,
             a0_checkpoint=a0.checkpoint,a0_sha256=a0.sha256,inference_ready=False,
             extra={"prediction_units":units,"source_exports":str(cli.flow_input_dir),
                    "point_system_sha256":provenance["manifest"]["point_system"]["frozen_system_sha256"],
                    "f03_scope":cli.f03_scope,"r3_weighting":cli.r3_weighting,
                    "requires_frozen_point_export":True})
    (output/"complete").write_text("complete\n",encoding="utf-8")


def main(argv=None):
    cli=parse_args(argv)
    import random
    import numpy as np
    import torch
    key=ArtifactKey(cli.backbone,cli.dataset,cli.pred_len,cli.exog,cli.seed)
    registry=ArtifactRegistry(cli.registry)
    random.seed(cli.seed); np.random.seed(cli.seed); torch.manual_seed(cli.seed)
    if cli.gpu>=0:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --gpu -1")
        device=torch.device(f"cuda:{cli.gpu}")
        torch.cuda.manual_seed_all(cli.seed)
    else:
        device=torch.device("cpu")
    if cli.scratch_dir: cli.scratch_dir.mkdir(parents=True,exist_ok=True)
    if cli.mode=="probability":
        from tools.fpem_identity_probability import run_probability
        run_probability(cli,registry,key,device)
    elif cli.mode=="flow": run_flow(cli,registry,key,device)
    else: run_points(cli,registry,key,device)


if __name__=="__main__":
    main()
