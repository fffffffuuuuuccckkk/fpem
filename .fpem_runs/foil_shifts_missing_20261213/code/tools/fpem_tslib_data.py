"""One TSLib data/forecast path for archived FPEM A0s and new ablations.

The head operates in the backbone's internal coordinates.  The downstream
records are centered in dataset coordinates, using only the input mean; we
restore that mean before passing predictions to the ordinary TSLib evaluator.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from data_provider.data_factory import data_provider
from models.PatchTST_PredictiveEnvIV import Model
from models.predictive_env.periodic_exog import periodic_features_for_dataset
from tools import run_predictive_env_iv_patchtst as legacy


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_trusted_checkpoint(path):
    """Load only a user-owned, hash-verified registry checkpoint."""
    import inspect
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = False
    return torch.load(path, **options)


def config_args(source, key, cli, protocol=None):
    """Use the actual historical architecture config, never infer from metrics."""
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]]
        defaults = vars(legacy.parse_args())
    finally:
        sys.argv = old_argv
    defaults.update(source)
    args = SimpleNamespace(**defaults)
    for name, actual in (("backbone", key.backbone), ("dataset_name", key.dataset),
                         ("pred_len", key.horizon), ("seed", key.seed)):
        if str(getattr(args, name)).lower() != str(actual).lower():
            raise ValueError(f"A0 config {name} does not match requested registry key")
    args.backbone = key.backbone.lower()
    if args.backbone not in ("patchtst", "itransformer", "moderntcn", "dlinear"):
        raise ValueError("unsupported registry A0 backbone")
    if args.backbone=="dlinear":
        if key.exog!="exog_off":
            raise ValueError("official DLinear A0 has no exogenous input; use exog_off")
        args.model="DLinear"
        args.moving_avg=int(source.get("moving_avg",25))
        args.individual=bool(source.get("individual",False))
    args.task_name = "long_term_forecast"
    args.features = source.get("features", "M")
    if args.features != "M":
        raise ValueError("archived EIIL3 experiments are multivariate (features=M)")
    args.data = (key.dataset if key.dataset in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
                 else "custom")
    args.label_len = int(source.get("label_len", min(48, args.seq_len // 2)))
    args.embed = "timeF"
    args.seasonal_patterns = "Monthly"
    args.augmentation_ratio = 0
    args.num_workers = cli.num_workers
    args.batch_size = cli.extract_batch_size or args.batch_size
    args.inverse = bool(cli.inverse)
    args.use_amp = False
    args.use_multi_gpu = False
    args.use_gpu = cli.gpu >= 0
    args.gpu = cli.gpu
    args.gpu_type = "cuda"
    args.use_dtw = False
    args.train_epochs = cli.a0_epochs or int(args.warmup_epochs)
    args.learning_rate = float(cli.a0_lr or args.lr)
    args.patience = cli.patience
    args.lradj = cli.lradj
    args.exog_enabled = key.exog == "exog_on"
    args.periodic_mode = (protocol or {}).get("periodic_mode", cli.periodic_mode)
    args.exog_gate_init = float((protocol or {}).get("fusion_gate_init", 0.0))
    # The archive may have been copied from another server. Prefer an explicit
    # data directory, otherwise the saved location or the common local layout.
    filename = Path(str(args.data_path)).name
    if cli.data_path:
        filename = cli.data_path
    saved = Path(str(args.root_path)) / filename
    if cli.root_path:
        options = [Path(cli.root_path) / filename]
    else:
        root = Path(cli.dataset_root)
        folder = ("ETT-small" if args.data != "custom" else
                  {"ExchangeRate":"exchange_rate","Electricity":"electricity",
                   "Weather":"weather","Traffic":"traffic","Solar":"solar",
                   "ILI":"illness"}.get(key.dataset, key.dataset.lower()))
        options = [saved, root / "all_datasets" / folder / filename,
                   root / folder / filename]
    path = next((p.resolve() for p in options if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"dataset absent; searched {options}; use --root-path")
    args.root_path, args.data_path = str(path.parent), path.name
    return args


class HistoryCalendarDataset(Dataset):
    """TSLib sample contract; only the encoder-side marks are replaced."""
    def __init__(self, base, args, split):
        self.base = base
        self.calendar = (periodic_features_for_dataset(base, args.dataset_name,
                         split, mode=args.periodic_mode) if args.exog_enabled else None)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y, x_mark, y_mark = self.base[index]
        if self.calendar is not None:
            x_mark = self.calendar[index:index + len(x)]
        return x, y, x_mark, y_mark


def datasets_and_loaders(args, split):
    # All split/scaler/boundary choices come from TSLib, not custom CSV parsing.
    base, loader = data_provider(args, split)
    wrapped = HistoryCalendarDataset(base, args, split)
    if args.exog_enabled:
        loader = DataLoader(wrapped, batch_size=args.batch_size,
                            shuffle=split != "test", num_workers=args.num_workers,
                            drop_last=False)
    if base.data_x.shape[-1] != args.enc_in:
        raise ValueError("A0 channel count differs from TSLib dataset")
    return base, wrapped, loader


class A0Forecast(nn.Module):
    """Use the existing A0 encoder and actual linear head under TSLib forward."""
    def __init__(self, args, core=None):
        super().__init__()
        self.backbone=args.backbone
        if self.backbone=="dlinear":
            from models.DLinear import Model as DLinear
            if args.exog_enabled:
                raise ValueError("standard DLinear A0 cannot consume exogenous tokens")
            self.core=DLinear(args,individual=args.individual) if core is None else core
            self.exog_enabled=False
            return
        cfg = legacy.model_config(args, "A0")
        cfg.exog_token_enabled = args.exog_enabled
        cfg.exog_gate_init = args.exog_gate_init
        self.core = Model(cfg) if core is None else core
        self.exog_enabled = args.exog_enabled

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if self.backbone=="dlinear":
            return self.core(x_enc,x_mark_enc,x_dec,x_mark_dec)
        hidden, shift, scale = self.core.encode(
            x_enc, exog=x_mark_enc if self.exog_enabled else None)
        return self.core.forecast_head(hidden).transpose(1, 2) * scale + shift


def load_a0(checkpoint, provenance, key, cli, device):
    payload = load_trusted_checkpoint(checkpoint)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("unsupported A0 format; expected archived token/reference payload")
    metadata = provenance.get("metadata", {})
    protocol = metadata.get("protocol", provenance.get("protocol", {}))
    source = payload.get("model_config")
    if not isinstance(source, dict):
        config_path = Path(checkpoint).parent / "base_run_config.json"
        if not config_path.is_file():
            config_path = Path(checkpoint).parent / "a0_original_config.json"
        if config_path.is_file():
            source = read_json(config_path)
        elif cli.a0_config:
            source = read_json(cli.a0_config)
        else:
            raise ValueError("legacy A0 needs its archived base_run_config.json")
    args = config_args(source, key, cli, protocol)
    if payload.get("arm") in ("token", "baseline"):
        if (payload["arm"] == "token") != (key.exog == "exog_on"):
            raise ValueError("A0 token/baseline arm mismatch")
    elif key.exog == "exog_on" and payload.get("format") != "fpem_tslib_a0_v1":
        raise ValueError("legacy shared reference cannot be used as exogenous A0")
    signature = payload.get("signature")
    if signature:
        expected = legacy.reference_signature(args)
        for name in ("backbone", "dataset_name", "data_path", "seq_len", "pred_len",
                     "d_model", "d_ff", "n_heads", "e_layers", "dropout", "seed", "enc_in"):
            if name in signature and signature[name] != expected[name]:
                raise ValueError(f"A0 signature mismatch: {name}")
    # Where an archive provides an exact CSV digest, verify the current data.
    csv_digest = protocol.get("csv_sha256")
    if csv_digest and legacy.file_sha256(Path(args.root_path) / args.data_path) != csv_digest:
        raise ValueError("dataset CSV differs from the A0 provenance")
    model = A0Forecast(args)
    if signature is not None:
        legacy.load_shared_reference_state(model.core, payload["state_dict"])
    else:
        model.core.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, args


def train_a0(args, device, output):
    """Run the ordinary TSLib optimizer, criterion, early stopping and LR schedule."""
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    class A0Experiment(Exp_Long_Term_Forecast):
        def _acquire_device(self):
            return device

        def _build_model(self):
            return A0Forecast(self.args).float()

        def _get_data(self, flag):
            base, _, loader = datasets_and_loaders(self.args, flag)
            return base, loader

    args.checkpoints = str(Path(output))
    experiment = A0Experiment(args)
    experiment.train("tslib_a0")
    model = experiment.model.eval().requires_grad_(False)
    return model


@torch.no_grad()
def centered_forecast(model, history, marks, *, factor_history=False):
    """Frozen forecast and optional linear-head design in A0-centered units."""
    if model.backbone == "dlinear":
        shift = history.mean(dim=1, keepdim=True)
        scale = history.var(dim=1, keepdim=True, unbiased=False).add(1e-5).sqrt()
        result = (model(history, marks) - shift, shift, scale, None)
        if factor_history:
            from torch.nn.functional import adaptive_avg_pool1d
            parts = model.core.decompsition(history)
            pooled = [adaptive_avg_pool1d(x.transpose(1,2), 8) for x in parts]
            return (*result, torch.cat([v for x in pooled for v in (x.mean(1), x.std(1,unbiased=False))], dim=1))
        return result
    hidden, shift, scale = model.core.encode(history, exog=marks if model.exog_enabled else None)
    design = model.core.head_flatten(hidden.permute(0, 1, 3, 2))
    result = (model.core.head_linear(design).transpose(1, 2) * scale, shift, scale, design)
    if factor_history:
        from torch.nn.functional import adaptive_avg_pool1d
        summary = torch.stack((hidden.mean((1,2)), hidden.std((1,2),unbiased=False)), dim=1)
        return (*result, adaptive_avg_pool1d(summary,16).flatten(1))
    return result


@torch.no_grad()
def extract_split(model, args, split, device, stride=1, need_features=True,
                  scratch=None, *, need_design=True, history_exog=False, factor_history=False):
    """Keep row order [window,channel]. Cache only the linear design, no H/NPZ."""
    from tools.run_fpem_dppm_g1_r3_full import history_key

    base, wrapped, _ = datasets_and_loaders(args, split)
    ids = np.arange(0, len(base), stride, dtype=np.int64)
    if not len(ids):
        raise ValueError(f"empty TSLib {split} split")
    loader = DataLoader(Subset(wrapped, ids.tolist()), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers, drop_last=False)
    model.eval()
    n, c, t = len(ids), int(args.enc_in), int(args.pred_len)
    result = {}
    cursor = 0
    known, representation = [], []
    for x, y, mark, _ in loader:
        x = x.float().to(device)
        mark = mark.float().to(device)
        y = y[:, -t:].float().to(device)
        frame = centered_forecast(model, x, mark, factor_history=factor_history)
        centered, shift, scale, features = frame[:4]
        if factor_history:
            representation.append(frame[4].cpu().numpy())
        b = len(x)
        actual = centered + shift
        if not torch.isfinite(actual).all():
            raise ValueError(f"nonfinite A0 predictions on {split}")
        tensors = {
            "a0": centered.transpose(1, 2).reshape(b*c, t),
            "y": (y-shift).transpose(1, 2).reshape(b*c, t),
            "shift": shift.transpose(1, 2).reshape(b*c, 1),
            "ratio": scale.transpose(1, 2).reshape(b*c, 1),
            # Retain exact dataset-scale labels for standardized evaluation.
            "truth_native": y.transpose(1, 2).reshape(b*c, t),
            "a0_native": actual.transpose(1, 2).reshape(b*c, t),
        }
        if need_features:
            tensors["key"]=history_key(x,64).reshape(b*c,64)
            if need_design:
                if features is None:
                    raise ValueError("DLinear requires full-model F03")
                tensors["design"]=features.reshape(b*c,-1)
            if history_exog and model.exog_enabled:
                from models.predictive_env.environment_guided import history_exog_summary
                known.append(history_exog_summary(mark).cpu().numpy())
        if cursor == 0 and scratch is not None and need_features:
            import shutil
            required = sum(n*c*tensor.shape[1]*4 for tensor in tensors.values())
            free = shutil.disk_usage(scratch).free
            if required + 16*2**20 > free:
                raise OSError(f"{split} temporary features need {required/2**30:.2f} GiB; "
                              f"only {free/2**30:.2f} GiB free. Set --scratch-dir or train/val stride.")
        for name, tensor in tensors.items():
            array = tensor.detach().float().cpu().numpy()
            if name not in result:
                shape = (n*c, array.shape[1])
                if scratch is not None and need_features:
                    result[name] = np.lib.format.open_memmap(
                        Path(scratch) / f"{split}_{name}.npy", mode="w+",
                        dtype=np.float32, shape=shape)
                else:
                    result[name] = np.empty(shape, dtype=np.float32)
            result[name][cursor*c:(cursor+b)*c] = array
        cursor += b
    if cursor != n:
        raise AssertionError("TSLib windows dropped during feature extraction")
    result.update(start=np.repeat(ids, c), channel=np.tile(np.arange(c), n))
    if known:
        result["history_exog"] = np.concatenate(known)
    if representation:
        result["factor_history"] = np.concatenate(representation)
    raw = ({name: torch.from_numpy(result[field].reshape(n,c,t).transpose(0,2,1))
            for name, field in (("base","a0_native"),("truth","truth_native"))}
           if split == "train" and need_features else None)
    return result, base, raw


def teacher_from_train(cli, raw, record, channels, source_q=None):
    """Legacy-only cached or freshly fitted scale/bias supervision."""
    from models.predictive_env.eiil_environment import PredictiveConflictEnvironment, require_legacy_eiil
    require_legacy_eiil()
    ids = record["start"][::channels]
    if source_q is not None:
        with np.load(source_q, allow_pickle=False) as saved:
            if not np.array_equal(saved["sample_id"], ids):
                raise ValueError("cached teacher sample IDs do not match TRAIN")
            q = saved["q"].astype(np.float32)
        info = {"source": str(source_q)}
    else:
        algorithm = PredictiveConflictEnvironment(
            len(ids), env_num=3, steps=cli.eiil_steps, lr=.1, seed=cli.seed,
            diagnostic_samples=min(256, len(ids)), random_partition_repeats=10,
            quality_diagnostics=True)
        q, info = algorithm.update(raw["base"], raw["truth"],
                                   np.arange(len(ids)), source_split="train")
        q = np.asarray(q, dtype=np.float32)
    if (q.shape != (len(ids), 3) or not np.isfinite(q).all()
            or np.min(q) < 0 or not np.allclose(q.sum(1), 1, atol=2e-4)):
        raise ValueError("invalid teacher q")
    return np.repeat(q, channels, axis=0), q, ids, info
