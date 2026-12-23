#!/usr/bin/env python3
"""Real, resumable ExchangeRate iTransformer 24->24 point + residual-Flow pilot.

Example (after putting exchange_rate.csv in the usual TSLib dataset folder):
  python tools/run_fpem_colab_short_probability.py \
    --data-root dataset/all_datasets/exchange_rate \
    --output-dir /content/drive/MyDrive/fpem_exchange_24_pilot --gpu 0

The default is author-style binary scalar-probe EIIL and Gaussian-prior Flow.
The older environment-mixture evaluation can be selected explicitly:
  python tools/run_fpem_colab_short_probability.py \
    --data-root dataset/all_datasets/exchange_rate \
    --output-dir /content/drive/MyDrive/fpem_exchange_identity_24 \
    --point-protocol identity_entropy \
    --flow-modes environment_mixture baseline --gpu 0

This is a single chronological forward holdout, not multi-fold OOF. A0,
EIIL teacher/router, F03 and R3 are fitted/selected only inside early TRAIN.
The identity/entropy protocol fits F03 then R3 and evaluates an environment
mixture Flow. A seq_len+pred_len purge separates those windows from the
later TRAIN residuals used by Flow. The point model uses early-TRAIN-only
scaling; all reported scores are decoded into TSLib's standard full-TRAIN
standardized coordinates. Flow selection uses standard VAL; TEST is touched
only after all Flow modes have been selected. Uncalibrated intervals are not
confidence intervals.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import math
import os
import random
import sys
import types
import uuid
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from data_provider.data_factory import data_provider
from models.predictive_env.eiil3_linear_correction import correction_design
from models.predictive_env.original_eiil import (
    ORIGINAL_EIIL_ENV_NUM, ORIGINAL_EIIL_PROTOCOL, ORIGINAL_EIIL_LR, configure_eiil_options,
)
from models.predictive_env.probability_heads import ProbabilityHeadBank
from models.predictive_env.environment_mixture_flow import EnvironmentMixtureResidualFlow
from models.predictive_env.environment_gaussian_prior_flow import (EnvironmentGaussianPriorFlow,
    fit_environment_gaussian_prior)
from tools.fpem_ablation_stages import (
    BundlePredictor, bundle_from_result, forecast, mse_mae, route, run_stages,
)
from tools.fpem_tslib_data import A0Forecast, centered_forecast, config_args, teacher_from_train
from tools.fpem_identity_entropy_stages import (
    IdentityEntropyPredictor, run_identity_entropy_stages, teacher_from_record, prepare_environment,
    attach_full_f03_prediction,
)
from tools.fpem_flow_evaluation import (distribution_scores, MixtureUncertaintyRecorder,
                                        SOFT_MIXTURE_SAMPLING, GAUSSIAN_PRIOR_SAMPLING,
                                        GAUSSIAN_PRIOR_TEST_DRAWS, ENVIRONMENT_FREE_SAMPLING,
                                        FACTOR_PRIOR_SAMPLING, evaluate_crps_batches)
from utils.fpem_artifacts import ArtifactKey
from utils.fpem_evaluation import ForecastMetricAccumulator


FLOW_HEAD = "residual_flow_complementary"
LEGACY_FLOW_MODES = ("baseline", "complementary", "u_condition", "complementary_u")
FLOW_MODES = LEGACY_FLOW_MODES + ("environment_mixture", "gaussian_prior")
ENVIRONMENT_FLOW_MODES = ("environment_mixture", "gaussian_prior")
DIRECT_FLOW_MODES = ENVIRONMENT_FLOW_MODES + ("environment_guided", "factor_prior")
CRPS_ONLY_MODES = ("gaussian_prior", "environment_guided", "factor_prior")
FACTOR_FLOW_FIELDS = ("condition", "point", "invariant", "truth", "scale", "factors")
POINT_VARIANTS = ("A0", "F03", "R3", "R3+F03")
IDENTITY_POINT_VARIANTS = ("A0", "F03", "R3", "F03+R3")
FLOW_ANCHOR_COMBINATIONS = {"A0":"Flow", "F03":"F03+Flow", "R3":"R3+Flow", "F03+R3":"F03+R3+Flow"}


def flow_combination(cli):
    return FLOW_ANCHOR_COMBINATIONS[getattr(cli,"flow_anchor","F03+R3")]


def identity_point_variants(cli):
    anchor=getattr(cli,"flow_anchor","F03+R3")
    return IDENTITY_POINT_VARIANTS if anchor=="F03+R3" else tuple(dict.fromkeys(("A0",anchor)))


def flow_output_dir(output, cli):
    """One Flow artifact directory per selected point anchor; allow old resumes."""
    output = Path(output)
    combination = output / flow_combination(cli)
    if (getattr(cli,"resume",False) and not combination.exists() and (output/"flow").exists()
            and getattr(cli,"f03_scope","head")=="head"
            and getattr(cli,"flow_anchor","F03+R3")=="F03+R3"):
        return output
    combination.mkdir(parents=True, exist_ok=True)
    return combination


def replay_full_model(a0_model, bundle):
    state = bundle["components"].get("full_model")
    if state is None:
        return None
    from tools.fpem_full_model_f03 import load_full_f03
    return load_full_f03(a0_model,state)


def attach_replay(record, bundle, a0_model, dataset, ids, device, cli, *, model=None):
    """F03 native forward in prefix-scaled raw windows, then A0-centered record."""
    full_batch=getattr(cli,"f03_full_batch_size",None) or min(int(cli.batch_size),8)
    return attach_full_f03_prediction(record,bundle,a0_model,dataset,ids,device,
        pred_len=int(a0_model.core.pred_len),batch_size=full_batch,
        num_workers=cli.num_workers,model=model)


def point_report_rows(bundles, variants, a0_model, a0_sha, datasets, ids, records,
                      prefix, full, device, cli, *, anchor_bundle=None):
    """Evaluate variants in native forward coordinates; share identical F03 replay."""
    rows = []
    anchor_state = (anchor_bundle or {}).get("components",{}).get("full_model")
    predictor_type = IdentityEntropyPredictor if cli.point_protocol=="identity_entropy" else BundlePredictor
    for name in variants:
        bundle=bundles[name]
        state=bundle["components"].get("full_model")
        already_attached = state is not None and state is anchor_state
        clone=None if already_attached else replay_full_model(a0_model,bundle)
        predictor=predictor_type(bundle,a0_sha256=a0_sha,device=device)
        for split in ("val","test"):
            record=records[split]
            if state is not None and (not already_attached or "f03" not in record):
                record=attach_replay(record,bundle,a0_model,datasets[split],ids[split],device,cli,model=clone)
            score=point_scores(record,predictor.predict(record),prefix,full)
            rows.append({"method":name,"split":split,"MSE":score["mse"],"MAE":score["mae"],
                         "rows":len(ids[split])})
        del clone
    return rows


def save_point_variant_reports(output,bundles,rows,a0_sha,point_sha,*,a0_reference="../a0.pt"):
    """Expose each method beneath run_id, without copying giant selected model states."""
    for name,bundle in bundles.items():
        folder=Path(output)/name
        folder.mkdir(parents=True,exist_ok=True)
        subset=[row for row in rows if row["method"]==name]
        reports={row["split"]:row for row in subset}
        write_json(folder/"metrics.json",{"variant":name,
            "f03_scope":bundle.get("f03_scope","head"),
            "r3_weighting":bundle.get("r3_weighting","entropy"),
            "A0_sha256":a0_sha,"point_bundle_sha256":point_sha,
            "reference_checkpoint":a0_reference,"bundle_checkpoint":"../point_bundles.pt",
            "bundle_key":name,"selection":bundle.get("selection",{}),**reports})
        save_csv(folder/"point_metrics.csv",subset)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trusted(path):
    """Only this pilot's own checkpoints; compatible with Colab/torch 1.x."""
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = False
    return torch.load(path, **options)


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_json(path, value):
    def native(item):
        if isinstance(item, dict):
            return {str(key): native(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [native(val) for val in item]
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, torch.Tensor):
            return item.detach().cpu().tolist()
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite JSON metric")
        return item
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(native(value), indent=2, sort_keys=True,
                                    ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "dataset/all_datasets/exchange_rate")
    p.add_argument("--data-path", default="exchange_rate.csv")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--registry", type=Path, default=ROOT/"results"/"artifact_registry",
                   help="shared identity EIIL + history Router registry")
    p.add_argument("--gpu", type=int, default=0, help="-1 for CPU")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--smoke-test", action="store_true",
                   help="synthetic CPU plumbing only; never a scientific result")
    p.add_argument("--resume", action="store_true", help="resume completed A0/point/Flow phases")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--e-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--a0-epochs", type=int, default=5)
    p.add_argument("--a0-lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--point-epochs", type=int, default=5)
    p.add_argument("--point-protocol", choices=("legacy", "identity_entropy"),
                   default="identity_entropy")
    p.add_argument("--f03-scope",choices=("head","full"),default=None,
                   help="full (default for formal training): initialize all parameters from selected A0")
    p.add_argument("--f03-full-batch-size",type=int,default=None)
    p.add_argument("--f03-full-alphas",default="0,0.1,0.25,0.5,1")
    p.add_argument("--f03-allow-mse-only",action="store_true",
                   help="include lambda=0 head/full candidate (full F03 default searches positive penalties)")
    p.add_argument("--flow-anchor",choices=tuple(FLOW_ANCHOR_COMBINATIONS),default="F03+R3",
                   help="point forecast fixed before residual bank/Flow fitting")
    p.add_argument("--head-lrs", default="0.0001")
    p.add_argument("--lambda-values", default="0.01")
    p.add_argument("--variation-lrs", default="0.0003,0.001")
    p.add_argument("--router-epochs", type=int, default=20)
    p.add_argument("--router-lr", type=float, default=.01)
    p.add_argument("--eiil-steps", type=int, default=None,help="original EIIL default: 10000")
    p.add_argument("--env-num", type=int, default=None,help="original EIIL uses K=2")
    p.add_argument("--eiil-lr", type=float, default=None,help="original EIIL default: 0.001")
    p.add_argument("--eiil-balance", type=float, default=None,help="original EIIL uses zero")
    p.add_argument("--r3-entropy-lambdas", default="0.1,1")
    p.add_argument("--r3-weighting", choices=("entropy","collision","concentration"), default=None,
                   help="collision: q**2; concentration: q*(K*sum(q**2)-1)/(K-1); both unnormalized without Shannon loss")
    p.add_argument("--point-stride", type=int, default=1)
    p.add_argument("--flow-stride", type=int, default=1)
    p.add_argument("--extract-batch-size", type=int, default=64)
    p.add_argument("--flow-modes", nargs="+", choices=FLOW_MODES,
                   default=None)
    p.add_argument("--flow-epochs", type=int, default=3)
    p.add_argument("--flow-lrs", nargs="+", type=float, default=[1e-4])
    p.add_argument("--flow-batch-size", type=int, default=32)
    p.add_argument("--flow-dim", type=int, default=64)
    p.add_argument("--flow-patch-len", type=int, default=16)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--flow-val-samples", type=int, default=16, help="M draws per environment for environment_mixture; total draws otherwise")
    p.add_argument("--flow-test-samples", type=int, default=100, help="M draws per environment for environment_mixture; total draws otherwise")
    p.add_argument("--flow-chunk-size", type=int, default=8)
    p.add_argument("--flow-prior-variance-floor", type=float, default=1e-6,
                   help="numerical variance stabilization in the Gaussian residual coordinates")
    p.add_argument("--save-flow-samples", action="store_true",
                   help="save the Gaussian-prior TEST draws [N,100,H,C] as an NPY file")
    p.add_argument("--modulation-lambda", type=float, default=.75)
    p.add_argument("--grad-clip", type=float, default=1.)
    a = p.parse_args(argv)
    try:
        configure_eiil_options(a)
    except ValueError as error:
        p.error(str(error))
    if a.f03_scope is None:
        a.f03_scope="head" if a.point_protocol=="legacy" or a.smoke_test else "full"
    if a.r3_weighting is None:
        a.r3_weighting="entropy" if a.point_protocol=="legacy" else "collision"
    if a.smoke_test and a.f03_scope=="full":
        p.error("random-record synthetic smoke exercises head-only plumbing; use --f03-scope head")
    if a.f03_full_batch_size is not None and a.f03_full_batch_size<1:
        p.error("--f03-full-batch-size must be positive")
    if a.point_protocol=="legacy" and (a.f03_scope!="head" or a.flow_anchor!="F03+R3"):
        p.error("historical legacy uses head-only F03 and its previous combined Flow anchor")
    if a.point_protocol == "legacy" and os.environ.get("FPEM_ALLOW_LEGACY_EIIL") != "1":
        p.error("legacy training is historical only; use the default original EIIL or explicitly set FPEM_ALLOW_LEGACY_EIIL=1")
    if a.r3_weighting in ("collision","concentration") and a.point_protocol!="identity_entropy":
        p.error("collision/concentration R3 require --point-protocol identity_entropy")
    if a.flow_modes is None:
        a.flow_modes = (["gaussian_prior"] if a.point_protocol == "identity_entropy"
                        else list(LEGACY_FLOW_MODES))
    if a.gpu < -1 or any(getattr(a, key) <= 0 for key in (
        "batch_size", "a0_epochs", "a0_lr", "patience", "point_epochs",
        "router_epochs", "eiil_steps", "point_stride", "flow_stride",
        "extract_batch_size", "flow_epochs", "flow_batch_size", "flow_dim",
        "flow_patch_len", "flow_steps", "flow_val_samples", "flow_test_samples",
        "flow_chunk_size", "grad_clip")):
        p.error("positive counts/rates required and GPU must be >= -1")
    if a.flow_val_samples < 2 or a.flow_test_samples < 2:
        p.error("Flow needs at least two Monte Carlo samples")
    if not a.flow_lrs or any(lr <= 0 for lr in a.flow_lrs):
        p.error("positive Flow learning rates required")
    if len(set(a.flow_modes)) != len(a.flow_modes):
        p.error("duplicate Flow modes")
    if (not math.isfinite(a.eiil_lr) or a.eiil_lr <= 0 or
            not math.isfinite(a.eiil_balance) or a.eiil_balance < 0):
        p.error("EIIL learning rate must be positive and balance nonnegative")
    if a.point_protocol == "legacy" and any(mode in ENVIRONMENT_FLOW_MODES for mode in a.flow_modes):
        p.error("environment-conditioned Flow requires --point-protocol identity_entropy")
    if a.point_protocol == "identity_entropy" and any(
            mode not in (*ENVIRONMENT_FLOW_MODES, "baseline") for mode in a.flow_modes):
        p.error("identity_entropy supports gaussian_prior or the previous environment_mixture and baseline")
    if "gaussian_prior" in a.flow_modes:
        if a.flow_modes != ["gaussian_prior"] or a.flow_test_samples!=GAUSSIAN_PRIOR_TEST_DRAWS:
            p.error("gaussian_prior is a CRPS-only experiment with exactly 100 total TEST trajectories")
        if not math.isfinite(a.flow_prior_variance_floor) or a.flow_prior_variance_floor<=0:
            p.error("positive finite Gaussian prior variance floor required")
    elif a.save_flow_samples:
        p.error("--save-flow-samples is only supported by gaussian_prior")
    if a.flow_dim != 64:
        p.error("pilot historical key is 64-D; keep --flow-dim 64")
    return a


def make_args(cli, target):
    # config_args adds the complete original A0 architecture/TSLib attributes.
    key = ArtifactKey("itransformer", "ExchangeRate", 24, False, cli.seed)
    source = dict(backbone="itransformer", dataset_name="ExchangeRate",
                  root_path=str(cli.data_root.resolve()), data_class="custom",
                  data_path=cli.data_path, target=target, freq="d", enc_in=8,
                  seq_len=24, pred_len=24, seed=cli.seed, warmup_epochs=cli.a0_epochs,
                  lr=cli.a0_lr, batch_size=cli.batch_size, d_model=cli.d_model,
                  d_ff=cli.d_ff, n_heads=cli.n_heads, e_layers=cli.e_layers,
                  dropout=cli.dropout)
    bridge = SimpleNamespace(num_workers=cli.num_workers,
        extract_batch_size=cli.batch_size, inverse=False, gpu=cli.gpu,
        a0_epochs=cli.a0_epochs, a0_lr=cli.a0_lr, patience=cli.patience,
        lradj="type1", periodic_mode="both", root_path=cli.data_root,
        dataset_root=cli.data_root.parent, data_path=cli.data_path)
    args = config_args(source, key, bridge)
    if args.enc_in != 8 or args.seq_len != 24 or args.pred_len != 24:
        raise AssertionError("this pilot is exactly ExchangeRate 24->24 with eight channels")
    return args


def partition_windows(train_windows, span):
    # Window start IDs, not sample row counts; every adjacent stage is purged.
    point_end = int(train_windows * .50)
    inner_start = point_end + span
    inner_end = int(train_windows * .65)
    flow_start = inner_end + span
    if min(point_end, inner_end - inner_start, train_windows - flow_start) < 64:
        raise ValueError("ExchangeRate TRAIN too short for point/innerVAL/Flow purge")
    return dict(point_fit=(0, point_end), point_select=(inner_start, inner_end),
                flow_fit=(flow_start, train_windows), purge=span)


class PrefixScaledDataset(Dataset):
    """Re-express TSLib samples using only point-fit TRAIN scaling statistics."""
    def __init__(self, base, full_mean, full_scale, prefix_mean, prefix_scale):
        self.base = base
        self.full_mean = np.asarray(full_mean, np.float32)
        self.full_scale = np.asarray(full_scale, np.float32)
        self.prefix_mean = np.asarray(prefix_mean, np.float32)
        self.prefix_scale = np.asarray(prefix_scale, np.float32)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y, x_mark, y_mark = self.base[index]
        def convert(value):
            raw = np.asarray(value, np.float32) * self.full_scale + self.full_mean
            return np.asarray((raw - self.prefix_mean) / self.prefix_scale,
                              dtype=np.float32)
        return convert(x), convert(y), x_mark, y_mark


def a0_loader(wrapped, indices, cli, shuffle=False):
    generator = torch.Generator().manual_seed(cli.seed) if shuffle else None
    return DataLoader(Subset(wrapped, list(map(int, indices))),
                      batch_size=cli.batch_size, shuffle=shuffle,
                      generator=generator, num_workers=cli.num_workers,
                      drop_last=False)


@torch.no_grad()
def score_a0(model, loader, device):
    model.eval()
    squared = absolute = count = 0.
    for x, y, xm, ym in loader:
        x, y, xm, ym = (value.float().to(device) for value in (x, y, xm, ym))
        prediction = model(x, xm, None, ym)
        error = prediction - y[:, -prediction.shape[1]:]
        squared += float(error.square().sum())
        absolute += float(error.abs().sum())
        count += error.numel()
    return dict(mse=squared/count, mae=absolute/count, values=int(count))


def train_a0(cli, args, wrapped, parts, prefix, device, output):
    checkpoint = output / "a0.pt"
    protocol = getattr(cli, "a0_protocol", "point_prefix_only_24_24_v1")
    seed_all(cli.seed)
    model = A0Forecast(args).to(device)
    if checkpoint.is_file():
        payload = load_trusted(checkpoint)
        if payload.get("protocol") != protocol:
            raise ValueError("A0 resume checkpoint protocol mismatch")
        model.load_state_dict(payload["state_dict"], strict=True)
        return model.eval().requires_grad_(False), sha256(checkpoint), payload["selection"]
    fit = np.arange(*parts["point_fit"], cli.point_stride)
    select = np.arange(*parts["point_select"])
    train_loader = a0_loader(wrapped, fit, cli, shuffle=True)
    val_loader = a0_loader(wrapped, select, cli)
    optimizer = torch.optim.Adam(model.parameters(), lr=cli.a0_lr)
    best, stale, history = float("inf"), 0, []
    selected_state = selected_info = None
    for epoch in range(1, cli.a0_epochs + 1):
        model.train()
        sq = count = 0.
        for x, y, xm, ym in train_loader:
            x, y, xm, ym = (value.float().to(device) for value in (x, y, xm, ym))
            prediction = model(x, xm, None, ym)
            loss = F.mse_loss(prediction, y[:, -args.pred_len:])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite A0 loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sq += float(loss.detach()) * prediction.numel()
            count += prediction.numel()
        val = score_a0(model, val_loader, device)
        entry = dict(epoch=epoch, fit_mse=sq/count, inner_val_mse=val["mse"])
        history.append(entry)
        print("A0", entry, flush=True)
        if val["mse"] < best - 1e-10:
            best, stale = val["mse"], 0
            selected_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}
            selected_info = entry
        else:
            stale += 1
            if stale >= cli.patience:
                break
    model.load_state_dict(selected_state, strict=True)
    selection = dict(best=selected_info, history=history,
                     selection_split="purged_inner_TRAIN", point_fit_rows=len(fit),
                     point_select_rows=len(select))
    atomic_torch_save(dict(protocol=protocol, state_dict=selected_state,
                           selection=selection, model_config=vars(args),
                           prefix_scaler=prefix), checkpoint)
    return model.eval().requires_grad_(False), sha256(checkpoint), selection


def history_key(x, size=64):
    series = x.transpose(1, 2).float()
    norm = (series - series.mean(-1, keepdim=True)) / (
        series.var(-1, keepdim=True, unbiased=False).add(1e-5).sqrt())
    return F.interpolate(norm.reshape(-1, 1, series.shape[-1]), size=size,
                         mode="linear", align_corners=False).reshape(x.shape[0], x.shape[2], size)


@torch.no_grad()
def extract(model, wrapped, indices, cli, device, *, need_design=True):
    """Actual frozen A0 hidden/head records; preserve [window,channel] order."""
    index = np.asarray(indices, dtype=np.int64)
    if len(index) == 0:
        raise ValueError("empty extraction index")
    loader = DataLoader(Subset(wrapped, index.tolist()),
                        batch_size=cli.extract_batch_size, shuffle=False,
                        num_workers=cli.num_workers, drop_last=False)
    fields = {name: [] for name in ("key", "y", "a0", "ratio", "shift")}
    if need_design:
        fields["design"]=[]
    if model.exog_enabled and (getattr(cli, "r3_training", "routed") != "routed"
                               or getattr(cli, "flow_family", None) == "environment_guided"):
        fields["history_exog"] = []
    factor_history = getattr(cli,"r3_training","routed") in ("predictive_factors", "environment_confidence")
    if factor_history:
        fields["factor_history"] = []
    horizon = model.core.pred_len
    for x, y, xm, _ in loader:
        x, y = x.float().to(device), y.float().to(device)
        marks = xm.float().to(device) if model.exog_enabled else None
        c = x.shape[2]
        frame = centered_forecast(model, x, marks, factor_history=factor_history)
        centered, shift, scale, features = frame[:4]
        values = {
            "key": history_key(x).reshape(len(x)*c, 64),
            "y": (y[:, -horizon:] - shift).transpose(1, 2).reshape(len(x)*c, horizon),
            "a0": centered.transpose(1, 2).reshape(len(x)*c, horizon),
            "ratio": scale.transpose(1, 2).reshape(len(x)*c, 1),
            "shift": shift.transpose(1, 2).reshape(len(x)*c, 1),
        }
        if need_design:
            if features is None:
                raise ValueError("DLinear requires full-model F03")
            values["design"]=features.reshape(len(x)*c,-1)
        if "history_exog" in fields:
            from models.predictive_env.environment_guided import history_exog_summary
            values["history_exog"] = history_exog_summary(marks)
        if factor_history:
            values["factor_history"] = frame[4]
        for name, value in values.items():
            fields[name].append(value.float().cpu().numpy())
    record = {name: np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
              for name, chunks in fields.items()}
    record.update(start=np.repeat(index, c), channel=np.tile(np.arange(c), len(index)))
    if not np.isfinite(record["a0"]).all():
        raise FloatingPointError("nonfinite frozen A0 prediction")
    return record


def prefix_to_tslib(values, channels, prefix, full):
    values = np.asarray(values, np.float32)
    ch = np.asarray(channels, np.int64)
    gain = prefix["scale"][ch] / full["scale"][ch]
    offset = (prefix["mean"][ch] - full["mean"][ch]) / full["scale"][ch]
    return values * gain[:, None] + offset[:, None]


def point_scores(record, prediction, prefix, full):
    pred = prefix_to_tslib(prediction + record["shift"], record["channel"], prefix, full)
    truth = prefix_to_tslib(record["y"] + record["shift"], record["channel"], prefix, full)
    return mse_mae(pred, truth)


def flow_arrays(record, bundle, a0_sha, prefix, full, channels, patch_len, device):
    """Real frozen point/router/R3 context in TSLib full-TRAIN scale."""
    predictor = BundlePredictor(bundle, a0_sha256=a0_sha, device=device)
    point_centered = predictor.predict(record)
    head_centered = forecast(record, bundle["components"]["head_after_r3"])
    q = route(predictor.router, record["key"])
    design = correction_design(record["a0"], record["key"])
    expert_parts, correction_parts = [], []
    with torch.no_grad():
        for offset in range(0, len(design), 1024):
            x = torch.from_numpy(design[offset:offset+1024]).to(device)
            weights = torch.from_numpy(q[offset:offset+1024]).to(device)
            candidates, correction, _ = predictor.correction_model(x, weights)
            expert_parts.append(candidates.cpu().numpy())
            correction_parts.append(correction.cpu().numpy())
    experts_prefix = np.concatenate(expert_parts)
    correction_prefix = np.concatenate(correction_parts)
    identity = float(np.max(np.abs(point_centered - head_centered - correction_prefix)))
    if identity > 1e-4:
        raise AssertionError(f"frozen point decomposition differs by {identity}")
    n_flat, horizon = point_centered.shape
    if n_flat % channels:
        raise ValueError("flat records must contain every channel per window")
    n = n_flat // channels
    expected_channel = np.tile(np.arange(channels), n)
    if not np.array_equal(record["channel"], expected_channel):
        raise ValueError("record channel/order is not [window,channel]")
    gain = prefix["scale"][expected_channel] / full["scale"][expected_channel]
    point = prefix_to_tslib(point_centered + record["shift"],
                            expected_channel, prefix, full)
    invariant = prefix_to_tslib(head_centered + record["shift"],
                                expected_channel, prefix, full)
    truth = prefix_to_tslib(record["y"] + record["shift"],
                            expected_channel, prefix, full)
    experts = experts_prefix * gain[:, None, None]
    scale = record["ratio"] * gain[:, None]
    def sequence(flat):
        return np.ascontiguousarray(flat.reshape(n, channels, horizon).transpose(0, 2, 1),
                                    dtype=np.float32)
    arrays = {
        "point": sequence(point), "invariant": sequence(invariant),
        "truth": sequence(truth),
        "scale": np.ascontiguousarray(scale.reshape(n, channels, 1).transpose(0, 2, 1),
                                      dtype=np.float32),
        "q": np.ascontiguousarray(q.reshape(n, channels, 3), dtype=np.float32),
        "experts": np.ascontiguousarray(experts.reshape(n, channels, 3, horizon),
                                        dtype=np.float32),
        "condition": np.ascontiguousarray(
            np.repeat(record["key"].reshape(n, channels, 1, 64),
                      math.ceil(horizon / patch_len), axis=2), dtype=np.float32),
    }
    reconstructed = arrays["invariant"] + (
        arrays["q"][..., None] * arrays["experts"]).sum(2).transpose(0, 2, 1)
    decoded_gap = float(np.max(np.abs(arrays["point"] - reconstructed)))
    if decoded_gap > 2e-4:
        raise AssertionError(f"Flow point/invariant/expert identity gap {decoded_gap}")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("nonfinite Flow input")
    if (arrays["scale"] <= 0).any():
        raise ValueError("Flow history-only scale must be positive")
    return arrays, {"prefix_identity_max_abs": identity,
                    "tslib_identity_max_abs": decoded_gap, "windows": n}


def flow_arrays_identity(record, bundle, a0_sha, prefix, full,
                         channels, patch_len, device):
    """Decode a frozen sample-router point system into full-TRAIN TSLib units."""
    details = IdentityEntropyPredictor(
        bundle, a0_sha256=a0_sha, device=device).details(record, experts=True)
    point_centered = np.asarray(details["point"], np.float32)
    invariant_centered = np.asarray(details["invariant"], np.float32)
    correction = np.asarray(details["correction"], np.float32)
    if details["q"] is None:
        raise ValueError("Flow anchor needs a frozen history router even without R3")
    q = np.asarray(details["q"], np.float32)
    # q remains a normalized categorical distribution for Gaussian prior
    # estimation and residual sampling. Only the point correction uses the
    # selected unnormalized collision/concentration weights.
    correction_weights = np.asarray(details["correction_weights"], np.float32)
    n_flat, horizon = point_centered.shape
    if n_flat % channels:
        raise ValueError("point record must contain whole multivariate windows")
    n = n_flat // channels
    k = int(bundle.get("env_num", q.shape[-1]))
    # A0+Flow/F03+Flow omit R3 entirely, but retain the same soft router for
    # Gaussian prior estimation and categorical trajectory sampling.
    candidates = (np.zeros((n_flat,k,horizon),np.float32) if details["experts"] is None
                  else np.asarray(details["experts"], np.float32))
    if (q.shape != (n, k) or k<2 or correction_weights.shape != q.shape or candidates.shape != (n_flat, k, horizon)
            or not np.array_equal(record["channel"], np.tile(np.arange(channels), n))):
        raise ValueError("identity Flow needs sample q and ordered channel experts")
    weighted = (candidates * np.repeat(correction_weights, channels, axis=0)[:, :, None]).sum(1)
    prefix_gap = float(max(np.max(np.abs(point_centered-invariant_centered-correction)),
                           np.max(np.abs(correction-weighted))))
    if prefix_gap > 1e-4:
        raise AssertionError(f"identity point decomposition differs by {prefix_gap}")
    ch = np.asarray(record["channel"], np.int64)
    gain = prefix["scale"][ch] / full["scale"][ch]
    def sequence(flat):
        return np.ascontiguousarray(flat.reshape(n, channels, horizon).transpose(0, 2, 1),
                                    dtype=np.float32)
    point = prefix_to_tslib(point_centered + record["shift"], ch, prefix, full)
    invariant = prefix_to_tslib(invariant_centered + record["shift"], ch, prefix, full)
    truth = prefix_to_tslib(record["y"] + record["shift"], ch, prefix, full)
    arrays = {
        "point": sequence(point), "invariant": sequence(invariant),
        "truth": sequence(truth),
        "sample_id": np.ascontiguousarray(np.asarray(record["start"], np.int64)[::channels]),
        "scale": np.ones((n, 1, channels), np.float32),
        "q": np.ascontiguousarray(q),
        "correction_weights":np.ascontiguousarray(correction_weights),
        "experts": np.ascontiguousarray(
            (candidates * gain[:, None, None]).reshape(n, channels, k, horizon)),
        "condition": np.ascontiguousarray(
            np.repeat(record["key"].reshape(n, channels, 1, 64),
                      math.ceil(horizon / patch_len), axis=2), dtype=np.float32),
    }
    reconstruction = arrays["invariant"] + (
        arrays["correction_weights"][:, None, :, None] * arrays["experts"]).sum(2).transpose(0, 2, 1)
    decoded_gap = float(np.max(np.abs(arrays["point"] - reconstruction)))
    if decoded_gap > 2e-4:
        raise AssertionError(f"identity Flow point reconstruction differs by {decoded_gap}")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("nonfinite identity Flow input")
    return arrays, {"prefix_identity_max_abs":prefix_gap,
                    "tslib_identity_max_abs":decoded_gap, "windows":n,
                    "residual_units":"TSLib_full_TRAIN_standardized",
                    "q_shape":list(q.shape),
                    "r3_weighting":bundle.get("r3_weighting",bundle.get("provenance",{}).get("r3_weighting","entropy")),
                    "point_anchor":bundle["variant"],
                    "f03_scope":bundle.get("provenance",{}).get("f03_scope","head"),
                    "flow_q_semantics":"original_router_probabilities_not_squared"}


def save_residual_bank(output, arrays, record, channels, a0_sha, point_sha,
                       *, resume=False, q_source=None):
    """Persist one purged-TRAIN residual per window, with one q and sample ID."""
    folder = Path(output)
    bank_path, provenance_path = folder / "flow_residual_bank.npz", folder / "flow_residual_bank.json"
    residual = np.ascontiguousarray(arrays["truth"] - arrays["point"], np.float32)
    labels = "factors" if "factors" in arrays else "q"
    values = np.ascontiguousarray(arrays[labels], np.float32)
    sample_id = np.asarray(record["start"], np.int64)[::channels]
    if (residual.ndim != 3 or values.ndim!=2 or values.shape[0]!=len(residual)
            or values.shape[1]<(2 if labels=="q" else 1) or not np.isfinite(values).all()
            or sample_id.shape != (len(residual),)
            or not (np.diff(sample_id) > 0).all()):
        raise ValueError("residual bank must contain ordered [N,H,C] residuals and [N,D] supervision")
    expected = {"protocol":"purged_later_TRAIN_shared_residual_bank_v1",
                "A0_sha256":a0_sha, "point_bundle_sha256":point_sha,
                "rows":len(residual), "residual_shape":list(residual.shape),
                labels+"_shape":list(values.shape), "first_sample_id":int(sample_id[0]),
                "last_sample_id":int(sample_id[-1]),
                "metric_space":"TSLib_full_TRAIN_standardized",
                "no_environment_replication":True}
    if labels=="q":
        expected["train_environment_mass"] = values.astype(np.float64).sum(0).tolist()
    if q_source is not None:
        expected["q_source"] = q_source
    if bank_path.exists() or provenance_path.exists():
        if not resume or not bank_path.is_file() or not provenance_path.is_file():
            raise FileExistsError("existing residual bank requires matching --resume")
        previous = json.loads(provenance_path.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError("residual bank provenance changed")
        if previous.get("bank_sha256") != sha256(bank_path):
            raise ValueError("residual bank hash changed")
        with np.load(bank_path, allow_pickle=False) as saved:
            if (not np.array_equal(saved["r"], residual)
                    or not np.array_equal(saved[labels], values)
                    or not np.array_equal(saved["sample_id"], sample_id)):
                raise ValueError("residual bank content changed")
    else:
        temporary = bank_path.with_name(bank_path.stem + ".tmp.npz")
        np.savez_compressed(temporary, r=residual, sample_id=sample_id, **{labels:values})
        temporary.replace(bank_path)
        write_json(provenance_path, {**expected, "bank_sha256":sha256(bank_path)})
    return sha256(bank_path), json.loads(provenance_path.read_text(encoding="utf-8"))


def flow_bank(cli, mode, channels=8, pred_len=24):
    k = int(getattr(cli,"env_num",ORIGINAL_EIIL_ENV_NUM))
    if mode == "environment_guided":
        from models.predictive_env.environment_guided import EnvironmentGuidedResidualFlow
        return EnvironmentGuidedResidualFlow(cli.flow_dim, pred_len, patch_len=cli.flow_patch_len,
                  time_correlation=getattr(cli, "benchmark_time_correlation", 0.))
    if mode == "gaussian_prior":
        return EnvironmentGaussianPriorFlow(cli.flow_dim,pred_len,channels=channels,
                     patch_len=cli.flow_patch_len,environments=k)
    if mode == "environment_mixture":
        return EnvironmentMixtureResidualFlow(
            cli.flow_dim, pred_len, channels=channels, patch_len=cli.flow_patch_len,
            environments=k)
    return ProbabilityHeadBank(
        cli.flow_dim, pred_len, patch_len=cli.flow_patch_len,
        heads=(FLOW_HEAD,), softenv_environments=k,
        complementary_mode=mode, complementary_lambda=cli.modulation_lambda)


def factor_flow_config(cli, arrays):
    condition,point,factors = (np.shape(arrays[key]) for key in ("condition","point","factors"))
    if (len(point)!=3 or len(condition)!=4 or len(factors)!=2 or
            condition[:2]!=(point[0],point[2]) or factors[0]!=point[0]):
        raise ValueError("factor Flow requires aligned history conditions, forecasts and per-window factors")
    return {"dim":condition[-1], "pred_len":point[1], "channels":point[2],
            "factor_dim":factors[1], "patch_len":cli.flow_patch_len,
            "noise_floor":float(getattr(cli,"factor_noise_floor",1.))}


def flow_context(bank, batch):
    q = batch["q"]
    if q.ndim == 2:
        q = q[:, None, :].expand(-1, batch["point"].shape[2], -1)
    context = {"q": q, "invariant_prediction": batch["invariant"],
               "expert_corrections": batch["experts"]}
    if bank.heads[FLOW_HEAD].mode in ("u_condition", "complementary_u"):
        details = bank.heads[FLOW_HEAD].modulation_details(
            batch["point"], batch["scale"], **context)
        context["u_features"] = details["normalized_disagreement"]
    return context


def flow_evaluate(bank, split, cli, device, samples, seed, uncertainty_path=None,
                  *, test=False, sample_path=None):
    from tools.run_fpem_soft_environment_flow import ArraySplit
    from models.predictive_env.environment_guided import EnvironmentGuidedResidualFlow
    from models.predictive_env.factor_prior_flow import FactorPriorResidualFlow
    if isinstance(bank, (EnvironmentGuidedResidualFlow, FactorPriorResidualFlow)):
        factor_prior = isinstance(bank, FactorPriorResidualFlow)
        fields = FACTOR_FLOW_FIELDS if factor_prior else ("condition","point","invariant","truth","scale")
        source = ArraySplit("evaluation", split, fields=fields)
        return evaluate_crps_batches(bank,source,device,cli.flow_batch_size,
            samples,cli.flow_chunk_size,cli.flow_steps,seed,test=test,sample_path=sample_path,
            sampling_protocol=FACTOR_PRIOR_SAMPLING if factor_prior else ENVIRONMENT_FREE_SAMPLING,
            benchmark_decoder=getattr(cli,"benchmark_decoder",None),
            use_residual_scale=getattr(cli,"benchmark_residual_scale",False))
    source = ArraySplit("evaluation", split)
    if isinstance(bank,EnvironmentGaussianPriorFlow):
        return evaluate_crps_batches(bank,source,device,cli.flow_batch_size,
            samples,cli.flow_chunk_size,cli.flow_steps,seed,test=test,sample_path=sample_path,
            benchmark_decoder=getattr(cli,"benchmark_decoder",None))
    bank.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    names = ("CRPS", "WIS", "PICP_95", "MPIW_95", "EnergyScore",
             "mean_MSE", "mean_MAE", "inv_MSE", "inv_MAE")
    totals = {name: 0. for name in names}
    shared = ForecastMetricAccumulator()
    weighted = isinstance(bank, EnvironmentMixtureResidualFlow)
    uncertainty = MixtureUncertaintyRecorder(split, uncertainty_path) if weighted else None
    total_rows = 0
    with torch.no_grad():
        for batch in source.batches(cli.flow_batch_size, device):
            if weighted:
                result = bank.sample(
                    batch["condition"], batch["point"],
                    torch.ones_like(batch["scale"]), batch["q"], samples,
                    generator, chunk_size=cli.flow_chunk_size, steps=cli.flow_steps)
            else:
                result = bank.sample_head(
                    FLOW_HEAD, None, batch["condition"], batch["point"],
                    batch["scale"], samples, generator,
                    chunk_size=cli.flow_chunk_size, steps=cli.flow_steps,
                    environment_context=flow_context(bank, batch))
            metrics = distribution_scores(result, batch["truth"], batch["point"], weighted=weighted)
            shared.update(batch["point"].cpu().numpy(),
                          batch["truth"].cpu().numpy(),
                          None if weighted else result["y_samples"].movedim(1, 0).cpu().numpy())
            if uncertainty is not None:
                uncertainty.add(result)
            count = len(batch["point"])
            for name in names:
                totals[name] += float(metrics[name]) * count
            total_rows += count
    report = {name: totals[name] / total_rows for name in names}
    common = shared.result()
    if not weighted and abs(report["CRPS"] - common["crps"]) > 1e-4:
        raise AssertionError("probabilistic CRPS disagrees with shared TSLib evaluator")
    report.update(CRPS=report["CRPS"] if weighted else common["crps"], point_MSE=common["mse"],
                  point_MAE=common["mae"],
                  diagnostic_CRPS=totals["CRPS"] / total_rows)
    report.update(rows=total_rows, samples=samples*bank.environments if weighted else samples, steps=cli.flow_steps,
                  metric_space="TSLib_full_TRAIN_standardized",
                  interval_note="uncalibrated predictive intervals; no coverage guarantee")
    if uncertainty is not None:
        report.update(samples_per_environment=samples, uncertainty=uncertainty.finish(),
                      sampling_protocol=SOFT_MIXTURE_SAMPLING,
                      CRPS_definition="weighted_empirical_distribution")
    return report


def gaussian_prior_artifact(folder, fit_arrays, cli, a0_sha, point_sha, residual_bank_sha):
    """Fit once on the exact frozen TRAIN bank, independent of LR/epoch trials."""
    if not residual_bank_sha:
        raise ValueError("Gaussian prior requires a bound TRAIN residual bank")
    path=folder/"gaussian_prior.pt"
    binding={"A0_sha256":a0_sha,"point_bundle_sha256":point_sha,
             "residual_bank_sha256":residual_bank_sha,"source_split":"train",
             "prediction_units":"dataset_standardized",
             "variance_floor":getattr(cli,"flow_prior_variance_floor",1e-6)}
    if path.is_file():
        existing=load_trusted(path)
        if not cli.resume or existing.get("binding")!=binding:
            raise ValueError("Gaussian prior does not match the frozen TRAIN residual source")
        stats=existing["stats"]
    else:
        stats=fit_environment_gaussian_prior(fit_arrays,source_split="train",
                    variance_floor=binding["variance_floor"],prediction_units=binding["prediction_units"])
        atomic_torch_save({"binding":binding,"stats":stats},path)
    digest=sha256(path)
    prior_metadata=folder/"gaussian_prior.json"
    metadata={**binding,"prior_sha256":digest,"mean_shape":list(np.asarray(stats["mean"]).shape),
              "variance_shape":list(np.asarray(stats["variance"]).shape),"mass":stats["mass"],
              "train_size":stats["train_size"],"statistics":"soft_weighted_diagonal_residual_Gaussian"}
    if prior_metadata.exists():
        previous=json.loads(prior_metadata.read_text(encoding="utf-8"))
        if previous.get("prior_sha256")!=digest:
            raise ValueError("saved Gaussian prior hash mismatch")
    else:
        write_json(prior_metadata,metadata)
    return stats,digest


def train_flow_modes(cli, fit_arrays, val_arrays, a0_sha, point_sha, output, device,
                     residual_bank_sha=None):
    from itertools import product
    from models.predictive_env.environment_guided import residual_projection
    from models.predictive_env.factor_prior_flow import FactorPriorResidualFlow
    from tools.run_fpem_soft_environment_flow import ArraySplit
    seed_all(cli.seed)
    initial = {}
    guided = "environment_guided" in cli.flow_modes
    if any(mode not in DIRECT_FLOW_MODES for mode in cli.flow_modes):
        superset = flow_bank(cli, "complementary_u",
                             fit_arrays["point"].shape[2], fit_arrays["point"].shape[1])
        initial = {key: value.detach().cpu().clone()
                   for key, value in superset.state_dict().items()}
    reports = {}
    environment_objective = getattr(cli,"flow_env_objective","additive") or "additive"
    selection_metric = getattr(cli,"flow_selection_metric","CRPS")
    train_env_mass = (torch.from_numpy(np.asarray(fit_arrays["q"], np.float32).sum(0))
                      if guided or "environment_mixture" in cli.flow_modes else None)
    if train_env_mass is not None and train_env_mass.shape != (int(getattr(cli,"env_num",ORIGINAL_EIIL_ENV_NUM)),):
        raise ValueError("environment supervision requires one q [N,K] per TRAIN window")
    for mode in cli.flow_modes:
        factor_prior = mode=="factor_prior"
        factor_config = None
        train_fields = None
        if factor_prior:
            factor_config = factor_flow_config(cli,fit_arrays)
            if factor_flow_config(cli,val_arrays)!=factor_config:
                raise ValueError("TRAIN and VAL factor Flow dimensions differ")
            train_fields = FACTOR_FLOW_FIELDS
        elif mode=="environment_guided":
            train_fields = ("condition","point","truth","scale","q")
        train = (ArraySplit("later_TRAIN_flow_fit", fit_arrays, fields=train_fields)
                 if train_fields else ArraySplit("later_TRAIN_flow_fit", fit_arrays))
        folder = output / "flow" / mode
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "best.pt"
        selected_file = folder / "selection.json"
        prior,prior_sha=None,None
        mode_mass=train_env_mass
        if mode=="gaussian_prior":
            prior,prior_sha=gaussian_prior_artifact(folder,fit_arrays,cli,a0_sha,point_sha,residual_bank_sha)
            mode_mass=torch.as_tensor(prior["mass"],dtype=torch.float64)
        if cli.resume and checkpoint.is_file() and selected_file.is_file():
            payload = load_trusted(checkpoint)
            if (payload.get("A0_sha256") != a0_sha
                    or payload.get("point_bundle_sha256") != point_sha
                    or payload.get("mode") != mode
                    or (mode == "environment_mixture" and
                        (payload.get("residual_bank_sha256") != residual_bank_sha or
                         payload.get("sampling_protocol") != SOFT_MIXTURE_SAMPLING))
                    or (mode=="gaussian_prior" and
                        (payload.get("gaussian_prior_sha256")!=prior_sha or
                         payload.get("residual_bank_sha256")!=residual_bank_sha or
                         payload.get("sampling_protocol")!=GAUSSIAN_PRIOR_SAMPLING))
                    or (mode=="environment_guided" and
                        (payload.get("residual_bank_sha256")!=residual_bank_sha or
                         payload.get("sampling_protocol")!=ENVIRONMENT_FREE_SAMPLING or
                         payload.get("objective",{}).get("combination","additive")!=environment_objective))
                    or (factor_prior and
                        (payload.get("residual_bank_sha256")!=residual_bank_sha or
                         payload.get("flow_config")!=factor_config or
                         payload.get("sampling_protocol")!=FACTOR_PRIOR_SAMPLING or
                         payload.get("test_total_samples")!=GAUSSIAN_PRIOR_TEST_DRAWS))):
                raise ValueError(f"stale Flow checkpoint in {folder}")
            reports[mode] = json.loads(selected_file.read_text(encoding="utf-8"))
            continue
        best = None
        trace = []
        grid = (product(cli.flow_lrs, cli.flow_env_balance, cli.flow_env_mmd)
                if mode=="environment_guided" else ((lr,0.,0.) for lr in cli.flow_lrs))
        for lr,balance,mmd in grid:
            seed_all(cli.seed)
            bank = (FactorPriorResidualFlow(**factor_config) if factor_prior else
                    flow_bank(cli,mode,fit_arrays["point"].shape[2],fit_arrays["point"].shape[1])).to(device)
            if mode not in DIRECT_FLOW_MODES:
                state = {key: initial[key] for key in bank.state_dict()}
                bank.load_state_dict(state, strict=True)
            if mode=="gaussian_prior":
                bank.set_prior(prior)
            params = list(bank.parameters())
            objective = {}
            embedding = projection = None
            if mode=="environment_guided":
                objective = {"balance":balance, "mmd":mmd, "distill":cli.flow_env_distill,
                             "mmd_steps":cli.flow_mmd_steps, "mmd_dim":cli.flow_mmd_dim}
                if environment_objective!="additive":
                    objective["combination"]=environment_objective
                if cli.flow_env_distill:
                    embedding = torch.nn.Embedding(int(getattr(cli,"env_num",ORIGINAL_EIIL_ENV_NUM)), cli.flow_dim).to(device)
                    torch.nn.init.normal_(embedding.weight, std=.02)
                    params += list(embedding.parameters())
                if mmd:
                    projection = residual_projection(fit_arrays["point"].shape[2],fit_arrays["point"].shape[1],
                                                     cli.flow_mmd_dim,cli.seed+507,device)
            optimizer = torch.optim.Adam(params, lr=lr)
            for epoch in range(1, cli.flow_epochs + 1):
                bank.train()
                order = np.random.RandomState(cli.seed + epoch).permutation(train.size)
                limit = getattr(cli,"flow_batches_per_epoch",None)
                if limit is not None:
                    order = order[:limit * cli.flow_batch_size]
                total = count = 0.
                auxiliary = {}
                for batch in train.batches(cli.flow_batch_size, device, order):
                    if factor_prior:
                        loss, _ = bank.training_loss(batch["condition"],batch["point"],batch["truth"],
                                                      batch["scale"],batch["factors"])
                    elif mode=="environment_guided":
                        loss, terms = bank.training_loss(
                            batch["condition"],batch["point"],batch["truth"],batch["scale"],batch["q"],
                            train_env_mass=mode_mass,train_size=train.size,balance=balance,mmd=mmd,
                            mmd_steps=cli.flow_mmd_steps,projection=projection,embedding=embedding,
                            distill=cli.flow_env_distill,objective=environment_objective)
                        for name,value in terms.items():
                            auxiliary[name] = auxiliary.get(name,0.) + float(value)*len(batch["point"])
                    elif mode in ENVIRONMENT_FLOW_MODES:
                        loss, _ = bank.training_loss(
                            batch["condition"], batch["point"], batch["truth"],
                            torch.ones_like(batch["scale"]), batch["q"],
                            train_env_mass=mode_mass.to(device),
                            train_size=train.size)
                    else:
                        context = flow_context(bank, batch)
                        loss, _ = bank.training_losses(
                            None, batch["condition"], batch["point"],
                            batch["truth"], batch["scale"],
                            environment_context=context)[FLOW_HEAD]
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("nonfinite residual Flow loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(params, cli.grad_clip)
                    if not bool(torch.isfinite(norm)):
                        raise FloatingPointError("nonfinite Flow gradient")
                    optimizer.step()
                    total += float(loss.detach()) * len(batch["point"])
                    count += len(batch["point"])
                validation = flow_evaluate(
                    bank, val_arrays, cli, device, cli.flow_val_samples, cli.seed + 601)
                entry = {"mode": mode, "lr": lr, "epoch": epoch,
                         "fit_loss": total / count, "val_CRPS": validation["CRPS"]}
                if selection_metric != "CRPS":
                    entry["val_" + selection_metric] = validation[selection_metric]
                if objective:
                    entry.update(objective=objective,train_terms={k:v/count for k,v in auxiliary.items()})
                trace.append(entry)
                print("Flow", entry, flush=True)
                if best is None or validation[selection_metric] < best["val"][selection_metric]:
                    best = {"mode": mode, "lr": lr, "epoch": epoch,
                            "val": validation, "objective":objective,
                            "state_dict": {key: value.detach().cpu().clone()
                                           for key, value in bank.state_dict().items()}}
        payload = {"schema": "fpem_short24_flow_v1", "mode": mode,
                   "A0_sha256": a0_sha, "point_bundle_sha256": point_sha,
                   "state_dict": best["state_dict"], "lr": best["lr"],
                   "epoch": best["epoch"], "flow_config": (
                       bank.config() if mode in DIRECT_FLOW_MODES else {
                       "dim": cli.flow_dim, "pred_len": fit_arrays["point"].shape[1],
                       "patch_len": cli.flow_patch_len,
                       "modulation_lambda": cli.modulation_lambda})}
        if mode == "environment_mixture":
            payload["residual_bank_sha256"] = residual_bank_sha
            payload["sampling_protocol"] = SOFT_MIXTURE_SAMPLING
            payload["samples_per_environment"] = {"val":cli.flow_val_samples,"test":cli.flow_test_samples}
            payload["train_environment_mass"] = train_env_mass.tolist()
            payload["zero_support_environments"] = torch.nonzero(train_env_mass==0,as_tuple=False).flatten().tolist()
        elif mode == "gaussian_prior":
            payload.update(residual_bank_sha256=residual_bank_sha,gaussian_prior_sha256=prior_sha,
                           sampling_protocol=GAUSSIAN_PRIOR_SAMPLING,train_environment_mass=mode_mass.tolist(),
                           test_total_samples=GAUSSIAN_PRIOR_TEST_DRAWS)
        elif mode == "environment_guided":
            payload.update(residual_bank_sha256=residual_bank_sha,sampling_protocol=ENVIRONMENT_FREE_SAMPLING,
                           train_environment_mass=mode_mass.tolist(),objective=best["objective"],
                           test_total_samples=GAUSSIAN_PRIOR_TEST_DRAWS)
        elif factor_prior:
            payload.update(residual_bank_sha256=residual_bank_sha,
                           sampling_protocol=FACTOR_PRIOR_SAMPLING,
                           test_total_samples=GAUSSIAN_PRIOR_TEST_DRAWS)
        atomic_torch_save(payload, checkpoint)
        reports[mode] = {"selection_metric": "standard_VAL_" + selection_metric,
                         "selected_lr": best["lr"], "selected_epoch": best["epoch"],
                         "val": best["val"], "trace": trace,
                         "checkpoint": str(checkpoint),
                         "checkpoint_sha256": sha256(checkpoint)}
        if mode=="gaussian_prior":
            reports[mode].update(gaussian_prior_sha256=prior_sha,sampling_protocol=GAUSSIAN_PRIOR_SAMPLING)
        elif mode=="environment_guided":
            reports[mode].update(objective=payload["objective"],sampling_protocol=ENVIRONMENT_FREE_SAMPLING)
        elif factor_prior:
            reports[mode]["sampling_protocol"] = FACTOR_PRIOR_SAMPLING
        write_json(selected_file, reports[mode])
    return reports


def flow_test(cli, test_arrays, reports, a0_sha, point_sha, output, device,
              residual_bank_sha=None):
    from models.predictive_env.factor_prior_flow import FactorPriorResidualFlow
    results = {}
    for mode in cli.flow_modes:
        factor_config = factor_flow_config(cli,test_arrays) if mode=="factor_prior" else None
        folder=output/"flow"/mode
        payload = load_trusted(folder / "best.pt")
        if (payload.get("A0_sha256") != a0_sha
                or payload.get("point_bundle_sha256") != point_sha
                or payload.get("mode") != mode
                or (mode == "environment_mixture" and
                    (payload.get("residual_bank_sha256") != residual_bank_sha or
                     payload.get("sampling_protocol") != SOFT_MIXTURE_SAMPLING))
                or (mode=="gaussian_prior" and
                    (payload.get("residual_bank_sha256")!=residual_bank_sha or
                     payload.get("sampling_protocol")!=GAUSSIAN_PRIOR_SAMPLING or
                     payload.get("test_total_samples")!=GAUSSIAN_PRIOR_TEST_DRAWS or
                     payload.get("gaussian_prior_sha256")!=sha256(folder/"gaussian_prior.pt")))
                or (mode=="environment_guided" and
                    (payload.get("residual_bank_sha256")!=residual_bank_sha or
                     payload.get("sampling_protocol")!=ENVIRONMENT_FREE_SAMPLING or
                     payload.get("objective",{}).get("combination","additive")!=
                        (getattr(cli,"flow_env_objective","additive") or "additive") or
                     payload.get("test_total_samples")!=GAUSSIAN_PRIOR_TEST_DRAWS))
                or (factor_config is not None and
                    (payload.get("residual_bank_sha256")!=residual_bank_sha or
                     payload.get("flow_config")!=factor_config or
                     payload.get("sampling_protocol")!=FACTOR_PRIOR_SAMPLING or
                     payload.get("test_total_samples")!=GAUSSIAN_PRIOR_TEST_DRAWS))):
            raise ValueError("Flow/point dependency changed before TEST")
        bank = (FactorPriorResidualFlow(**factor_config) if factor_config is not None else
                flow_bank(cli,mode,test_arrays["point"].shape[2],test_arrays["point"].shape[1])).to(device)
        expected_prior={}
        if mode=="gaussian_prior":
            fitted=load_trusted(folder/"gaussian_prior.pt")
            if fitted["binding"].get("residual_bank_sha256")!=residual_bank_sha:
                raise ValueError("Gaussian prior source mismatch")
            bank.set_prior(fitted["stats"])
            expected_prior={name:tensor.detach().clone() for name,tensor in bank.state_dict().items()
                            if name.startswith("prior_")}
        bank.load_state_dict(payload["state_dict"], strict=True)
        if any(not torch.equal(bank.state_dict()[name],value) for name,value in expected_prior.items()):
            raise ValueError("Gaussian prior in checkpoint differs from TRAIN artifact")
        test_report = flow_evaluate(
            bank, test_arrays, cli, device, cli.flow_test_samples, cli.seed + 603,
            uncertainty_path=folder/"test_uncertainty.csv" if mode=="environment_mixture" else None,
            test=True,sample_path=folder/"test_samples.npy" if mode in CRPS_ONLY_MODES
            and getattr(cli,"save_flow_samples",False) else None)
        if mode == "environment_mixture":
            test_report["variance_decomposition"] = test_report["uncertainty"]
        results[mode] = {**reports[mode], "test":test_report}
    selected = min(cli.flow_modes, key=lambda mode: reports[mode]["val"][getattr(cli,"flow_selection_metric","CRPS")])
    return {"selected_by_VAL_CRPS": selected, "modes": results}


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def probability_metrics_row(mode,split,score):
    if mode in CRPS_ONLY_MODES:
        return {"method":mode,"split":split,**{key:score[key] for key in
                    ("CRPS","point_MSE","point_MAE","mean_MSE","mean_MAE","rows","samples")}}
    return {"method":mode,"split":split,"CRPS":score["CRPS"],"WIS":score["WIS"],
            "PICP_95":score["PICP_95"],"MPIW_95":score["MPIW_95"],"mean_MSE":score["mean_MSE"],
            "point_MSE":score["point_MSE"],"rows":score["rows"],
            "samples_per_environment":score.get("samples_per_environment"),
            "U_env_mean":score.get("uncertainty",{}).get("U_env_mean"),
            "U_res_mean":score.get("uncertainty",{}).get("U_res_mean")}


def synthetic_smoke(cli, device):
    if device.type != "cpu":
        raise ValueError("--smoke-test requires --gpu -1")
    output = cli.output_dir.resolve()
    if output.exists():
        raise FileExistsError("synthetic smoke output must be new")
    output.mkdir(parents=True)
    # The local legacy `ts` environment omits PyYAML. The point trainer's
    # trial logger imports it but never calls it; Colab's real run should
    # install the repository dependencies rather than rely on this fixture.
    try:
        import yaml  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("yaml")
        stub.safe_load = lambda *_: (_ for _ in ()).throw(
            RuntimeError("PyYAML is required outside synthetic smoke"))
        sys.modules["yaml"] = stub
    rng = np.random.RandomState(cli.seed)
    head = {"weight": torch.from_numpy(rng.normal(scale=.1,size=(24,8)).astype(np.float32)),
            "bias": torch.from_numpy(rng.normal(scale=.1,size=24).astype(np.float32))}
    def point_record(n):
        design = rng.normal(size=(n,8)).astype(np.float32)
        ratio = rng.uniform(.8,1.2,size=(n,1)).astype(np.float32)
        a0 = (design @ head["weight"].numpy().T + head["bias"].numpy()) * ratio
        return {"design":design,"ratio":ratio,"a0":a0,
                "y":a0+rng.normal(scale=.1,size=a0.shape).astype(np.float32),
                "key":rng.normal(size=(n,64)).astype(np.float32),
                "start":np.arange(n,dtype=np.int64),
                "channel":np.zeros(n,dtype=np.int64),
                "shift":np.zeros((n,1),np.float32)}
    point_data = {"A":point_record(64),"val":point_record(16),
                  "test":point_record(16)}
    smoke_cli = SimpleNamespace(output=output/"point_smoke",gpu=-1,seed=cli.seed,
        full_train=True,selection_split="val",epochs=1,batch_size=16,
        head_lrs="0.001",lambda_values="0.01",variation_lrs="0.001",
        router_epochs=1,router_lr=.01,eiil_steps=3,eiil_lr=ORIGINAL_EIIL_LR if cli.point_protocol=="identity_entropy" else .1,
        eiil_balance=0. if cli.point_protocol=="identity_entropy" else 1.,r3_entropy_lambdas="0.1",r3_weighting=cli.r3_weighting,env_num=cli.env_num,
        f03_scope="head",case_key="synthetic_smoke")
    if cli.point_protocol == "identity_entropy":
        teacher, _ = teacher_from_record(point_data["A"], 1, smoke_cli)
        point_results = run_identity_entropy_stages(
            smoke_cli, point_data, {"A0_sha256":"synthetic-a0"},
            head, teacher, 1, IDENTITY_POINT_VARIANTS)
        point_bundle = point_results[cli.flow_anchor]
        predictor = IdentityEntropyPredictor(
            point_bundle, a0_sha256="synthetic-a0", device="cpu")
    else:
        teacher = rng.dirichlet(np.ones(3),size=64).astype(np.float32)
        point_results = run_stages(smoke_cli, point_data,
            {"A0_sha256":"synthetic-a0"},head,{"A":teacher},
            ("F03","R3","R3+F03"))
        point_bundle = bundle_from_result("R3+F03",point_results["R3+F03"])
        predictor = BundlePredictor(
            point_bundle,a0_sha256="synthetic-a0",device="cpu")
    point_prediction = predictor.predict(point_data["test"])
    if point_prediction.shape != point_data["test"]["y"].shape:
        raise AssertionError("synthetic point bundle inference shape mismatch")
    def arrays(n):
        invariant = rng.normal(size=(n,24,1)).astype(np.float32)
        q = rng.dirichlet(np.ones(3), size=n).astype(np.float32)[:,None,:]
        experts = rng.normal(scale=.1,size=(n,1,3,24)).astype(np.float32)
        point = invariant + (q[...,None]*experts).sum(2).transpose(0,2,1)
        return {"condition":rng.normal(size=(n,1,2,64)).astype(np.float32),
                "point":point,"invariant":invariant,
                "truth":point+rng.normal(scale=.2,size=point.shape).astype(np.float32),
                "scale":np.ones((n,1,1),np.float32),"q":q,"experts":experts}
    if cli.point_protocol == "identity_entropy":
        unit_scaler = {"mean":np.zeros(1,np.float32),
                       "scale":np.ones(1,np.float32)}
        def decoded(record):
            return flow_arrays_identity(record, point_bundle, "synthetic-a0",
                                        unit_scaler, unit_scaler, 1,
                                        cli.flow_patch_len, device)[0]
        train, val, test = (decoded(point_data[key]) for key in ("A", "val", "test"))
    else:
        train, val, test = arrays(12), arrays(4), arrays(4)
    a0_sha, point_sha = "synthetic-a0", "synthetic-point"
    residual_bank_sha = None
    if cli.point_protocol == "identity_entropy":
        residual_bank_sha, _ = save_residual_bank(
            output, train, point_data["A"], 1, a0_sha, point_sha)
    flow_output=flow_output_dir(output,cli)
    reports = train_flow_modes(cli,train,val,a0_sha,point_sha,flow_output,device,
                               residual_bank_sha=residual_bank_sha)
    result = flow_test(cli,test,reports,a0_sha,point_sha,flow_output,device,
                       residual_bank_sha=residual_bank_sha)
    if cli.point_protocol == "identity_entropy":
        point_scores_smoke = {
            name:{space:mse_mae(IdentityEntropyPredictor(
                bundle,a0_sha256=a0_sha,device="cpu").predict(point_data[space]),
                point_data[space]["y"]) for space in ("val", "test")}
            for name,bundle in point_results.items()}
    else:
        point_scores_smoke = {name:value["scores"] for name,value in point_results.items()}
    write_json(output/"synthetic_smoke.json",{
        "scientific_result":False,"source":"generated random arrays only",
        "point_protocol":cli.point_protocol,
        "f03_scope":"head","flow_anchor":cli.flow_anchor,"flow_combination":flow_combination(cli),
        "residual_bank_sha256":residual_bank_sha,
        "point_stage_scores": point_scores_smoke,
        "result":result})
    print("Synthetic CPU smoke passed (not a scientific result):", output, flush=True)


def main(argv=None):
    cli = parse_args(argv)
    seed_all(cli.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if cli.gpu >= 0 and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --gpu -1 for CPU")
    device = torch.device(f"cuda:{cli.gpu}" if cli.gpu >= 0 else "cpu")
    if cli.smoke_test:
        synthetic_smoke(cli,device)
        return
    try:
        import yaml  # noqa: F401 - legacy EIIL3 trial logger imports PyYAML
    except ModuleNotFoundError as error:
        raise RuntimeError("Install PyYAML before the real Colab pilot: pip install pyyaml") from error
    csv_path = (cli.data_root / cli.data_path).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    if len(header) != 9 or "date" not in header:
        raise ValueError("ExchangeRate pilot expects date plus eight value columns")
    target = "OT" if "OT" in header else next(name for name in reversed(header) if name != "date")
    args = make_args(cli, target)
    train_base, _ = data_provider(args, "train")
    val_base, _ = data_provider(args, "val")
    test_base, _ = data_provider(args, "test")
    parts = partition_windows(len(train_base), args.seq_len + args.pred_len)
    full = {"mean": np.asarray(train_base.scaler.mean_, np.float32),
            "scale": np.asarray(train_base.scaler.scale_, np.float32)}
    raw_train = train_base.scaler.inverse_transform(train_base.data_x)
    # Last point-fit forecast ends here; no point-select or Flow-fit rows enter.
    prefix_rows = parts["point_fit"][1] + args.seq_len + args.pred_len - 1
    early = raw_train[:prefix_rows]
    prefix = {"mean": early.mean(0).astype(np.float32),
              "scale": early.std(0).clip(1e-8).astype(np.float32)}
    prefix["scale"][prefix["scale"] < 1e-7] = 1.
    manifest_cli = {key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(cli).items() if key != "resume"}
    # Historical head-only, default-anchor manifests remain resumable.
    if cli.f03_scope=="head":
        for key in ("f03_scope","f03_full_batch_size","f03_full_alphas","f03_allow_mse_only"):
            manifest_cli.pop(key,None)
        if cli.flow_anchor=="F03+R3":
            manifest_cli.pop("flow_anchor",None)
    if cli.r3_weighting == "entropy":
        manifest_cli.pop("r3_weighting", None)  # keep existing manifests resumable
    if "gaussian_prior" not in cli.flow_modes:
        manifest_cli.pop("flow_prior_variance_floor",None)
        manifest_cli.pop("save_flow_samples",None)
    if cli.point_protocol == "legacy":
        # Existing legacy protocol.json files remain resumable after this opt-in addition.
        for key in ("point_protocol", "eiil_lr", "eiil_balance",
                    "r3_entropy_lambdas"):
            manifest_cli.pop(key)
    manifest = {
        "protocol": ("real_single_forward_holdout_original_eiil_24_24_v1"
                     if cli.point_protocol == "identity_entropy"
                     else "real_single_forward_holdout_24_24_v1"),
        "environment_protocol":ORIGINAL_EIIL_PROTOCOL if cli.point_protocol=="identity_entropy" else "legacy",
        "case": "itransformer/ExchangeRate/24->24",
        "csv_sha256": sha256(csv_path), "source_csv": str(csv_path),
        "seed": cli.seed, "cli": manifest_cli,
        "parts": parts, "prefix_scaler_rows": prefix_rows,
        "prefix_scaler": prefix, "TSLib_full_TRAIN_scaler": full,
        "selection": "A0/F03/R3 early TRAIN inner validation; Flow standard VAL CRPS; TEST report only",
        "purge_rule": "between point-select and Flow-fit window starts >= seq_len+pred_len",
        "Flow_train_residual_source": "later_TRAIN_with_whole_point_system_frozen_before_its_first_forecast",
        "OOF_claim": "single forward holdout, not multi-fold OOF",
        "metric_space": "TSLib full-TRAIN standardized",
        "intervals": "raw uncalibrated predictive intervals, not confidence intervals",
    }
    if "environment_mixture" in cli.flow_modes:
        manifest["Flow_sampling_protocol"] = SOFT_MIXTURE_SAMPLING
    if "gaussian_prior" in cli.flow_modes:
        manifest["Flow_sampling_protocol"] = GAUSSIAN_PRIOR_SAMPLING
        manifest["forecast_task"]="100_total_predictive_trajectories_empirical_CRPS"
        manifest.pop("intervals",None)
    output = cli.output_dir.resolve()
    config_path = output / "protocol.json"
    if output.exists():
        if not cli.resume or not config_path.is_file():
            raise FileExistsError("existing output requires --resume and matching protocol.json")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != json.loads(json.dumps(manifest, default=lambda x: x.tolist())):
            raise ValueError("resume configuration/data/scaler differs from original run")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(config_path, manifest)
    if cli.resume and (output / "complete").is_file() and (output / "metrics.json").is_file():
        print("Reused complete pilot:", output, flush=True)
        return
    wrapped = {"train": PrefixScaledDataset(train_base, full["mean"], full["scale"],
                                             prefix["mean"], prefix["scale"]),
               "val": PrefixScaledDataset(val_base, full["mean"], full["scale"],
                                           prefix["mean"], prefix["scale"]),
               "test": PrefixScaledDataset(test_base, full["mean"], full["scale"],
                                            prefix["mean"], prefix["scale"])}
    model, a0_sha, a0_selection = train_a0(
        cli, args, wrapped["train"], parts, prefix, device, output)
    point_file = output / "point_bundles.pt"
    if cli.resume and point_file.is_file():
        saved = load_trusted(point_file)
        if saved.get("A0_sha256") != a0_sha:
            raise ValueError("point bundle belongs to another A0")
        if saved.get("point_protocol", "legacy") != cli.point_protocol:
            raise ValueError("point bundle protocol differs from requested protocol")
        if saved.get("r3_weighting", "entropy") != cli.r3_weighting:
            raise ValueError("point bundle uses a different R3 weighting rule")
        if saved.get("f03_scope","head") != cli.f03_scope:
            raise ValueError("point bundle uses a different F03 parameter scope")
        if cli.point_protocol=="identity_entropy" and saved.get("environment_protocol")!=ORIGINAL_EIIL_PROTOCOL:
            raise ValueError("point bundle predates the formal environment protocol")
        bundles = saved["bundles"]
        if cli.point_protocol=="identity_entropy" and set(bundles)!=set(identity_point_variants(cli)):
            raise ValueError("resumed point bundle variants do not match the selected Flow anchor")
    else:
        fit_ids = np.arange(*parts["point_fit"], cli.point_stride)
        inner_ids = np.arange(*parts["point_select"])
        point_fit = extract(model, wrapped["train"], fit_ids, cli, device,
                            need_design=cli.f03_scope=="head")
        c, h = args.enc_in, args.pred_len
        router_payload=None
        if cli.point_protocol == "identity_entropy":
            if any(p.requires_grad for p in model.parameters()):
                raise RuntimeError("A0 must remain frozen during environment discovery")
            teacher,router_payload,q_info = prepare_environment(cli.registry,
                ArtifactKey("itransformer","ExchangeRate",h,False,cli.seed),point_fit,args,cli,
                a0_sha256=a0_sha,data_sha256=manifest["csv_sha256"],
                normalization={"type":"point_prefix_only","mean":prefix["mean"].tolist(),"scale":prefix["scale"].tolist()},
                train_scope={"type":"purged_point_fit_TRAIN_prefix","point_fit":list(parts["point_fit"]),
                             "prefix_scaler_rows":prefix_rows,"stride":cli.point_stride})
            q_sha=q_info["q_sha256"]
        else:
            base = (point_fit["a0"] + point_fit["shift"]).reshape(-1,c,h).transpose(0,2,1)
            truth = (point_fit["y"] + point_fit["shift"]).reshape(-1,c,h).transpose(0,2,1)
            teacher, q_windows, q_ids, q_info = teacher_from_train(
                SimpleNamespace(seed=cli.seed, eiil_steps=cli.eiil_steps),
                {"base": torch.from_numpy(base.copy()),
                 "truth": torch.from_numpy(truth.copy())}, point_fit, c)
            np.savez_compressed(output / "teacher_q.npz", sample_id=q_ids, q=q_windows)
            q_sha=sha256(output / "teacher_q.npz")
        write_json(output / "teacher_q.json", q_info)
        point_inner = extract(model, wrapped["train"], inner_ids, cli, device,
                              need_design=cli.f03_scope=="head")
        standard_val_ids=np.arange(len(val_base))
        standard_val = extract(model, wrapped["val"], standard_val_ids, cli, device,
                               need_design=cli.f03_scope=="head")
        attempt = output / ("point_attempt_" + uuid.uuid4().hex[:8])
        attempt.mkdir(parents=True, exist_ok=False)
        point_cli = SimpleNamespace(output=attempt, seed=cli.seed, gpu=cli.gpu,
            require_cuda=cli.gpu>=0, full_train=True, selection_split="val",
            epochs=cli.point_epochs, batch_size=cli.batch_size,
            head_lrs=cli.head_lrs, lambda_values=cli.lambda_values,
            variation_lrs=cli.variation_lrs, router_lr=cli.router_lr,
            router_epochs=cli.router_epochs,
            env_num=cli.env_num,
            r3_entropy_lambdas=cli.r3_entropy_lambdas,
            r3_weighting=cli.r3_weighting,
            f03_scope=cli.f03_scope,f03_full_batch_size=cli.f03_full_batch_size,
            f03_full_alphas=cli.f03_full_alphas,f03_allow_mse_only=cli.f03_allow_mse_only,
            num_workers=cli.num_workers,
            case_key="itransformer/ExchangeRate/pred_24/seed_%d" % cli.seed)
        head = {key: value.detach().cpu().clone()
                for key, value in model.core.head_linear.state_dict().items()}
        meta = {"A0_sha256": a0_sha, "q_sha256": q_sha,
                "router_sha256":q_info.get("router_sha256"),"environment_artifact":q_info.get("artifact_dir"),
                "normalization": "point_prefix_only", "point_fit_last": int(fit_ids[-1]),
                "point_select_last": int(inner_ids[-1])}
        # The legacy stage API requires a report-only `test` record. Standard
        # VAL occupies that slot; actual TEST remains entirely unopened here.
        records = {"A": point_fit, "val": point_inner, "test": standard_val}
        if cli.point_protocol == "identity_entropy":
            stage_datasets={"A":wrapped["train"],"val":wrapped["train"],"test":wrapped["val"]}
            stage_ids={"A":fit_ids,"val":inner_ids,"test":standard_val_ids}
            full_context=({"a0_model":model,"datasets":stage_datasets,"sample_ids":stage_ids}
                          if cli.f03_scope=="full" else None)
            bundles = run_identity_entropy_stages(
                point_cli, records, meta, head, teacher, c, identity_point_variants(cli),
                router_payload=router_payload,full_context=full_context)
            early_scores={}
            for name,bundle in bundles.items():
                clone=replay_full_model(model,bundle)
                predictor=IdentityEntropyPredictor(bundle,a0_sha256=a0_sha,device=device)
                early_scores[name]={}
                for split in ("val","test"):
                    record=attach_replay(records[split],bundle,model,stage_datasets[split],stage_ids[split],
                                         device,cli,model=clone)
                    early_scores[name][split]=mse_mae(predictor.predict(record),record["y"])
                del clone
            point_selection = {name:bundle["selection"] for name,bundle in bundles.items()}
        else:
            result = run_stages(point_cli, records, meta, head, {"A": teacher},
                                ("F03", "R3", "R3+F03"))
            bundles = {name: bundle_from_result(name, value)
                       for name, value in result.items()}
            bundles["A0"] = {"schema":"fpem_ablation_stage_v1", "variant":"A0",
                             "A0_sha256":a0_sha,"components":{},
                             "provenance":{"source":"prefix-only frozen A0"},"selection":{}}
            early_scores = {name:value["scores"] for name,value in result.items()}
            point_selection = {name:value["selection"] for name,value in result.items()}
        atomic_torch_save({"A0_sha256": a0_sha, "bundles": bundles,
                           "point_selection": point_selection,
                           "point_protocol":cli.point_protocol,
                           "environment_protocol":ORIGINAL_EIIL_PROTOCOL if cli.point_protocol=="identity_entropy" else "legacy",
                           "r3_weighting":cli.r3_weighting,"f03_scope":cli.f03_scope},
                          point_file)
        write_json(output / "point_stage.json", {
            "A0_sha256": a0_sha, "A0_selection": a0_selection,
            "teacher_source": q_info, "teacher_q_sha256": q_sha,
            "point_bundle_sha256": sha256(point_file),
            "point_protocol":cli.point_protocol,
            "r3_weighting":cli.r3_weighting,
            "f03_scope":cli.f03_scope,
            "point_selection_split": "purged_inner_TRAIN",
            "report_only_stage_test_slot": "standard_TSLib_VAL_not_used_for_point_selection",
            "early_scores": early_scores})
        del point_fit, point_inner, standard_val
    point_sha = sha256(point_file)
    flow_fit_ids = np.arange(*parts["flow_fit"], cli.flow_stride)
    val_ids=np.arange(len(val_base)); test_ids=np.arange(len(test_base))
    flow_record = extract(model, wrapped["train"], flow_fit_ids, cli, device,
                          need_design=cli.f03_scope=="head")
    val_record = extract(model, wrapped["val"], val_ids, cli, device,
                         need_design=cli.f03_scope=="head")
    if cli.point_protocol == "identity_entropy":
        point_bundle = bundles[cli.flow_anchor]
        array_builder = flow_arrays_identity
        clone=replay_full_model(model,point_bundle)
        flow_record=attach_replay(flow_record,point_bundle,model,wrapped["train"],flow_fit_ids,device,cli,model=clone)
        val_record=attach_replay(val_record,point_bundle,model,wrapped["val"],val_ids,device,cli,model=clone)
        del clone
    else:
        point_bundle = bundles["R3+F03"]
        array_builder = flow_arrays
    flow_train, train_identity = array_builder(
        flow_record, point_bundle, a0_sha, prefix, full,
        args.enc_in, cli.flow_patch_len, device)
    flow_val, val_identity = array_builder(
        val_record, point_bundle, a0_sha, prefix, full,
        args.enc_in, cli.flow_patch_len, device)
    residual_bank_sha = residual_bank_info = None
    if cli.point_protocol == "identity_entropy":
        residual_bank_sha, residual_bank_info = save_residual_bank(
            output, flow_train, flow_record, args.enc_in, a0_sha, point_sha,
            resume=cli.resume)
    write_json(output / "flow_input_audit.json", {
        "flow_fit": train_identity, "standard_VAL": val_identity,
        "point_bundle_sha256": point_sha,
        "flow_anchor":cli.flow_anchor,"flow_combination":flow_combination(cli),
        "f03_scope":cli.f03_scope,
        "residual_bank":residual_bank_info,
        "no_point_fit_or_selection_windows_in_Flow_fit": True})
    flow_output=flow_output_dir(output,cli)
    flow_reports = train_flow_modes(
        cli, flow_train, flow_val, a0_sha, point_sha, flow_output, device,
        residual_bank_sha=residual_bank_sha)
    # TEST is first extracted after all Flow mode/LR/epoch selections exist.
    test_record = extract(model, wrapped["test"], test_ids, cli, device,
                          need_design=cli.f03_scope=="head")
    if cli.point_protocol=="identity_entropy":
        test_record=attach_replay(test_record,point_bundle,model,wrapped["test"],test_ids,device,cli)
    flow_test_arrays, test_identity = array_builder(
        test_record, point_bundle, a0_sha, prefix, full,
        args.enc_in, cli.flow_patch_len, device)
    flow_results = flow_test(cli, flow_test_arrays, flow_reports,
                             a0_sha, point_sha, flow_output, device,
                             residual_bank_sha=residual_bank_sha)
    point_variants = (identity_point_variants(cli) if cli.point_protocol == "identity_entropy"
                      else POINT_VARIANTS)
    point_rows = point_report_rows(bundles,point_variants,model,a0_sha,
        {"val":wrapped["val"],"test":wrapped["test"]},{"val":val_ids,"test":test_ids},
        {"val":val_record,"test":test_record},prefix,full,device,cli,anchor_bundle=point_bundle)
    flow_rows = []
    for mode, report in flow_results["modes"].items():
        for split in ("val", "test"):
            score = report[split]
            flow_rows.append(probability_metrics_row(mode,split,score))
    save_csv(output / "point_metrics.csv", point_rows)
    save_csv(output / "flow_metrics.csv", flow_rows)
    save_point_variant_reports(output,bundles,point_rows,a0_sha,point_sha)
    if flow_output != output:
        save_csv(flow_output/"flow_metrics.csv",flow_rows)
        write_json(flow_output/"metrics.json",{"flow_anchor":cli.flow_anchor,
                    "flow_combination":flow_combination(cli),"f03_scope":cli.f03_scope,
                    "point_bundle_sha256":point_sha,"residual_bank_sha256":residual_bank_sha,
                    "flow":flow_results})
    write_json(output / "metrics.json", {
        "A0_sha256":a0_sha,"point_bundle_sha256":point_sha,
        "point_protocol":cli.point_protocol,
        "f03_scope":cli.f03_scope,"flow_anchor":cli.flow_anchor,"flow_combination":flow_combination(cli),
        "residual_bank_sha256":residual_bank_sha,
        "point":point_rows,"flow":flow_results,
        "point_scaler":"fit only on point-fit TRAIN rows",
        "metric_scaler":"standard TSLib full-TRAIN scaler",
        "Flow_train":"purged later TRAIN; independent of every point training/selection label",
        "Flow_VAL_selection":"standard TSLib VAL, stride 1",
        "TEST":"standard TSLib TEST, stride 1, report only",
        "single_forward_holdout_not_multifold_OOF":True,
        **({"forecast_task":"100_total_predictive_trajectories_empirical_CRPS"} if "gaussian_prior" in cli.flow_modes else
           {"uncalibrated_intervals_not_confidence_intervals":True}),
        "TEST_identity":test_identity})
    (output / "complete").write_text("complete\n", encoding="utf-8")
    print("Complete:", output, "selected Flow by VAL CRPS:",
          flow_results["selected_by_VAL_CRPS"], flush=True)


if __name__ == "__main__":
    main()

