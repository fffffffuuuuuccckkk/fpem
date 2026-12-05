"""Reusable downstream stages for frozen-A0 EIIL3/F03/R3 ablations.

The caller supplies aligned, flattened records.  All predictions returned here
remain in the records' centered dataset scale; the caller restores ``shift``
before its final TSLib scoring.  Only TRAIN ``A`` is fitted.  VAL selects by
default; TEST selection is allowed solely as an explicit exploratory protocol.

Definitions intentionally match the existing FPEM scripts:
* F03: frozen-A0-initialized full head, soft-risk search, safe alpha to A0.
* R3: detached three-expert correction conditioned on [A0, history].
* R3+F03: freeze selected pure R3, then train only the A0 head on Y-R3.
* R3trick: fit correction on Y-F03_full, but select/infer from A0.
* shuffle: the same frozen-R3-then-head structure as R3+F03, but trained
  with event-shuffled TRAIN teacher q. This deliberately replaces the older
  forward F03+R3 shuffle control to remove the architecture confound.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import (
    EnvironmentLinearCorrection,
    correction_design,
)


SPACES = ("A", "B1", "B2", "C", "val", "test")
VARIANTS = ("A0", "F03", "R3", "R3+F03", "R3trick", "shuffle")
_EVALUATION = ("val", "test")
_TRAIN_ALIASES = ("B1", "B2", "C")


@torch.no_grad()
def route(network, history):
    """Same CPU student routing as relation_prototypes.route."""
    chunks = []
    for batch in torch.from_numpy(np.asarray(history, np.float32)).split(1024):
        chunks.append(torch.softmax(network(batch), dim=-1).numpy())
    return np.concatenate(chunks)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def mse_mae(prediction, truth):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return {"mse": float(np.mean(error * error)),
            "mae": float(np.mean(np.abs(error)))}


def forecast(record, state, batch=256):
    weight = state["weight"].detach().cpu().numpy()
    bias = state["bias"].detach().cpu().numpy()
    chunks = []
    for start in range(0, len(record["design"]), batch):
        end = start + batch
        chunks.append(((record["design"][start:end] @ weight.T + bias)
                       * record["ratio"][start:end]).astype(np.float32))
    return np.concatenate(chunks)


def interpolation(a0, trained, alpha):
    alpha = float(alpha)
    return {key: a0[key] + alpha * (trained[key] - a0[key])
            for key in ("weight", "bias")}


def corrected_record(record, fixed_correction):
    if fixed_correction.shape != record["y"].shape:
        raise ValueError("fixed R3 correction and target shapes differ")
    return {**record, "y": np.asarray(record["y"] - fixed_correction,
                                       dtype=np.float32)}


@torch.no_grad()
def predict_variation(model, features, q, device, batch_size=256):
    """Same batched inference as run_fpem_eiil3_cosa.predict."""
    corrections, uncertainties = [], []
    model.eval()
    for start in range(0, len(features), batch_size):
        end = start + batch_size
        x = torch.from_numpy(features[start:end]).to(device)
        weights = torch.from_numpy(q[start:end]).to(device)
        _, correction, uncertainty = model(x, weights)
        corrections.append(correction.cpu().numpy())
        uncertainties.append(uncertainty.cpu().numpy())
    return np.concatenate(corrections), np.concatenate(uncertainties)


@functools.lru_cache(maxsize=1)
def _legacy_training():
    """Import legacy trainers only when training, not for A0/bundle inference.

    Their shared-factor loader imports POSIX ``resource`` at module scope.
    Provide a minimal import-time compatibility object on Windows; these
    downstream stages never call that loader or its resource diagnostic.
    """
    temporary_resource = False
    try:
        import resource  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("resource")
        stub.RUSAGE_SELF = 0
        stub.getrusage = lambda _: types.SimpleNamespace(ru_maxrss=0)
        sys.modules["resource"] = stub
        temporary_resource = True
    try:
        from tools.run_fpem_eiil3 import fit_router
        from tools.run_fpem_eiil3_cosa import fit as fit_variation
        from tools.run_fpem_eiil3_r3_then_f03 import fit_head_after_r3
        from tools.run_fpem_eiil3_safe_full import (
            fit_head, fit_r3, parse_floats, supervision_for_ablation,
            val_alpha_and_mse,
        )
    finally:
        if temporary_resource:
            sys.modules.pop("resource", None)
    return types.SimpleNamespace(
        fit_router=fit_router, fit_variation=fit_variation,
        fit_head_after_r3=fit_head_after_r3, fit_head=fit_head, fit_r3=fit_r3,
        parse_floats=parse_floats,
        supervision_for_ablation=supervision_for_ablation,
        val_alpha_and_mse=val_alpha_and_mse,
    )


def _normalized_variants(variants: Iterable[str] | str) -> tuple[str, ...]:
    names = variants.split(",") if isinstance(variants, str) else list(variants)
    requested = tuple(dict.fromkeys(str(name).strip() for name in names))
    if not requested or any(name not in VARIANTS for name in requested):
        raise ValueError(f"variants must be drawn from {VARIANTS}")
    return requested


def _head_state(head) -> dict[str, torch.Tensor]:
    if isinstance(head, dict):
        source = (head["weight"], head["bias"])
    else:
        source = tuple(head)
    if len(source) != 2:
        raise ValueError("A0 head must be (weight, bias) or a state dict")
    weight, bias = (torch.as_tensor(value, dtype=torch.float32).detach().cpu().clone()
                    for value in source)
    if weight.ndim != 2 or bias.shape != (weight.shape[0],):
        raise ValueError("invalid A0 head shape")
    return {"weight": weight, "bias": bias}


def _validated_data(data, head_state):
    required = ("design", "key", "y", "a0", "ratio", "start")
    if any(space not in data for space in ("A", "val", "test")):
        raise ValueError("data needs A, val and test records")
    result = {}
    for space in ("A", "val", "test"):
        source = data[space]
        if any(field not in source for field in required):
            raise ValueError(f"{space} needs {required}")
        record = dict(source)
        for field in ("design", "key", "y", "a0", "ratio"):
            record[field] = np.ascontiguousarray(record[field], dtype=np.float32)
        record["start"] = np.asarray(record["start"])
        count = len(record["y"])
        if count == 0 or any(len(record[field]) != count for field in required):
            raise ValueError(f"{space} fields have mismatched or empty rows")
        if (record["design"].ndim != 2 or record["key"].shape != (count, 64)
                or record["y"].ndim != 2 or record["a0"].shape != record["y"].shape
                or record["ratio"].shape != (count, 1)):
            raise ValueError(f"{space} has invalid design/key/target/ratio shape")
        if record["design"].shape[1] != head_state["weight"].shape[1]:
            raise ValueError(f"{space} design and A0 head dimensions differ")
        if record["y"].shape[1] != head_state["weight"].shape[0]:
            raise ValueError(f"{space} horizon and A0 head dimensions differ")
        if any(not np.isfinite(np.asarray(record[field])).all()
               for field in ("design", "key", "y", "a0", "ratio")):
            raise ValueError(f"{space} contains nonfinite values")
        result[space] = record
    # The legacy full-TRAIN helpers use these aliases but do not partition A.
    result.update({space: result["A"] for space in _TRAIN_ALIASES})
    check_rows = min(64, len(result["A"]["a0"]))
    sample = {field: result["A"][field][:check_rows]
              for field in ("design", "ratio")}
    initialization = forecast(sample, head_state)
    max_error = float(np.max(np.abs(
        initialization - result["A"]["a0"][:check_rows])))
    if max_error > 1e-3:
        raise AssertionError(f"A0 head does not reproduce A0: max error {max_error}")
    return result, max_error


def _validated_a0_only_data(data):
    """A0 requires neither TRAIN nor head-design/history/router records."""
    result = {}
    for space in _EVALUATION:
        if space not in data or any(field not in data[space] for field in ("a0", "y")):
            raise ValueError("A0-only needs val/test records with a0 and y")
        record = dict(data[space])
        record["a0"] = np.ascontiguousarray(record["a0"], dtype=np.float32)
        record["y"] = np.ascontiguousarray(record["y"], dtype=np.float32)
        if (np.asarray(record["a0"]).ndim != 2
                or np.asarray(record["a0"]).shape != np.asarray(record["y"]).shape
                or len(record["a0"]) == 0):
            raise ValueError(f"{space} A0/target shapes differ or are empty")
        if not np.isfinite(record["a0"]).all() or not np.isfinite(record["y"]).all():
            raise ValueError(f"{space} A0/target contains nonfinite values")
        result[space] = record
    return result


def _stage_cli(cli, path):
    settings = dict(vars(cli))
    defaults = {
        "seed": 2021,
        "router_epochs": 30,
        "router_lr": .01,
        "epochs": 10,
        "batch_size": 128,
        "head_lrs": "0.00002,0.0001,0.0003,0.001",
        "lambda_values": "0.0001,0.01",
        "variation_lrs": "0.0001,0.0003,0.001,0.003",
        "selection_split": "val",
        "stop_on_gain": False,
        "gpu": 0,
        "pilot_search": False,
        "case_key": "supplied_records",
    }
    for name, default in defaults.items():
        settings.setdefault(name, default)
    if settings["selection_split"] not in _EVALUATION:
        raise ValueError("selection_split must be val or test")
    if settings["epochs"] < 1 or settings["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive")
    if settings["router_epochs"] < 1 or settings["router_lr"] <= 0:
        raise ValueError("router settings must be positive")
    # These stages are deliberately the safe_full full-TRAIN protocol.
    if settings.get("full_train", True) is False:
        raise ValueError("fpem_ablation_stages requires full TRAIN records")
    settings["full_train"] = True
    # The legacy safe_full protocol fixes router LR. With B1=A under full
    # TRAIN, pilot_search would otherwise choose router LR on TRAIN itself.
    settings["pilot_search"] = False
    # Search every variation LR in both real and shuffled branches, avoiding
    # unequal budgets from early stop-on-gain decisions.
    settings["stop_on_gain"] = False
    settings["output"] = path
    return argparse.Namespace(**settings)


def _device(cli):
    gpu = int(getattr(cli, "gpu", 0))
    if gpu >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    if gpu >= 0 and getattr(cli, "require_cuda", False):
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device("cpu")


def _scores(predictions, data):
    return {space: mse_mae(predictions[space], data[space]["y"])
            for space in _EVALUATION}


def _result(predictions, data, *, checkpoints=None, provenance=None, selection=None):
    return {
        "predictions": {space: np.asarray(predictions[space], dtype=np.float32)
                        for space in _EVALUATION},
        "scores": _scores(predictions, data),
        "checkpoints": checkpoints or {},
        "provenance": provenance or {},
        "selection": selection or {},
    }


def _persist_summary(path, result):
    dump(path / "stage.json", {key: value for key, value in result.items()
                               if key != "predictions"})


def _router(cli, data, teacher, meta, mode, path):
    legacy = _legacy_training()
    if teacher is None or "A" not in teacher:
        raise ValueError(f"{mode} requires TRAIN teacher['A']; A0 alone does not")
    q_train = np.asarray(teacher["A"], dtype=np.float32)
    if (q_train.shape != (len(data["A"]["y"]), 3)
            or not np.isfinite(q_train).all()
            or not np.allclose(q_train.sum(1), 1., atol=2e-4)):
        raise ValueError("TRAIN teacher q must be normalized [N,3]")
    aliased_teacher = {space: q_train for space in SPACES[:4]}
    changed, supervision_sha = legacy.supervision_for_ablation(
        aliased_teacher, data["A"]["start"], mode, cli.seed)
    path.mkdir(parents=True, exist_ok=False)
    router_cli = _stage_cli(cli, path)
    q, info = legacy.fit_router(router_cli, data, changed, meta)
    return q, {**info, "supervision": mode,
               "supervision_sha256": supervision_sha,
               "checkpoint": str(path / "router.pt")}


def _fit_safe_head(cli, data, q, original, path, *, fixed_correction=None):
    """Select existing F03/reverse-F03 loss, epoch, LR and safe alpha."""
    legacy = _legacy_training()
    path.mkdir(parents=True, exist_ok=False)
    selection_split = cli.selection_split
    if fixed_correction is None:
        training_records = data
        fitter = legacy.fit_head
        label = "F03"
    else:
        training_records = {space: corrected_record(data[space], fixed_correction[space])
                            for space in ("A", "val", "test")}
        training_records.update({space: training_records["A"]
                                 for space in _TRAIN_ALIASES})
        fitter = legacy.fit_head_after_r3
        label = "R3+F03"
    baseline_selected = mse_mae(
        data[selection_split]["a0"] + (
            0 if fixed_correction is None else fixed_correction[selection_split]),
        data[selection_split]["y"])["mse"]
    best = None
    trials = []
    grid = [("mse_only", 0.)] + [("mse_first_irm", lam)
                                for lam in legacy.parse_floats(cli.lambda_values)]
    for mode, lam in grid:
        for lr in legacy.parse_floats(cli.head_lrs):
            state, info = fitter(cli, training_records, q, original,
                                 mode, lam, lr, _device(cli))
            alpha, selected_mse = legacy.val_alpha_and_mse(
                training_records[selection_split],
                data[selection_split]["a0"], state)
            entry = {**info, "alpha": alpha, "selection_mse": selected_mse,
                     "selection_split": selection_split,
                     "anchor_selection_mse": baseline_selected}
            trials.append(entry)
            dump(path / "search.json", {"label": label, "trials": trials})
            if best is None or selected_mse < best[0] - 1e-8:
                best = (selected_mse, alpha, state, entry)
    _, alpha, state, selected = best
    safe_state = interpolation(original, state, alpha)
    checkpoint = path / "selected_head.pt"
    torch.save(safe_state, checkpoint)
    predictions = {space: forecast(data[space], safe_state)
                   for space in ("A", "val", "test")}
    if fixed_correction is not None:
        predictions = {space: predictions[space] + fixed_correction[space]
                       for space in predictions}
    if mse_mae(predictions[selection_split], data[selection_split]["y"])["mse"] > baseline_selected + 1e-5:
        raise AssertionError(f"{label} violated alpha=0 protection")
    return predictions, safe_state, {
        "selected": selected,
        "trials": len(trials),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint),
        "anchor_selection_mse": baseline_selected,
    }


def _fit_r3(cli, data, q, stable, path, label):
    legacy = _legacy_training()
    path.mkdir(parents=True, exist_ok=False)
    stable_alias = dict(stable)
    stable_alias.update({space: stable["A"] for space in _TRAIN_ALIASES})
    fit_cli = _stage_cli(cli, path)
    info = legacy.fit_r3(fit_cli, data, q, stable_alias, label, _device(cli))
    checkpoint = path / f"{label}_r3.pt"
    from tools.fpem_tslib_data import load_trusted_checkpoint
    state = load_trusted_checkpoint(checkpoint)
    model = EnvironmentLinearCorrection(
        correction_design(stable["A"], data["A"]["key"]).shape[1],
        data["A"]["y"].shape[1],
    ).to(_device(cli))
    model.load_state_dict(state)
    model.eval()
    corrections = {}
    predictions = {}
    for space in ("A", "val", "test"):
        design = correction_design(stable[space], data[space]["key"])
        correction, _ = predict_variation(model, design, q[space], _device(cli))
        corrections[space] = np.asarray(correction, np.float32)
        predictions[space] = stable[space] + corrections[space]
    if abs(info["scores"][cli.selection_split]["mse"] -
           mse_mae(predictions[cli.selection_split], data[cli.selection_split]["y"])["mse"]) > 1e-5:
        raise AssertionError("saved R3 checkpoint failed to reproduce selected score")
    return predictions, corrections, {
        **info, "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint)
    }


def _fit_r3_trick(cli, data, q, f03, a0, path):
    """Preserve the historical training/selection anchor mismatch exactly."""
    legacy = _legacy_training()
    path.mkdir(parents=True, exist_ok=False)
    features = {space: correction_design(a0[space], data[space]["key"])
                for space in ("A", "val", "test")}
    selected = cli.selection_split
    best = None
    trials = []
    device = _device(cli)
    for lr in legacy.parse_floats(cli.variation_lrs):
        model, info = legacy.fit_variation(
            features["A"], f03["A"], data["A"]["y"], q["A"],
            features[selected], a0[selected], data[selected]["y"], q[selected],
            lr, cli.epochs, cli.batch_size, cli.seed, device)
        trials.append(info)
        dump(path / "search.json", {"trials": trials})
        if best is None or info["B2_mse"] < best[0]:
            best = (info["B2_mse"], copy.deepcopy(model.cpu().state_dict()), info)
    checkpoint = path / "r3_trick.pt"
    torch.save(best[1], checkpoint)
    model = EnvironmentLinearCorrection(features["A"].shape[1],
                                        data["A"]["y"].shape[1]).to(device)
    model.load_state_dict(best[1])
    predictions = {}
    diagnostics = {}
    for space in ("val", "test"):
        correction, _ = predict_variation(model, features[space], q[space], device)
        predictions[space] = a0[space] + correction
        diagnostics[space] = mse_mae(f03[space] + correction, data[space]["y"])
    return predictions, {
        "selected": best[2], "trials": len(trials),
        "fit_target": "Y - F03_full_forecast",
        "selection_and_inference_anchor": "A0_only",
        "features": "A0_forecast_plus_history_key",
        "F03_anchor_diagnostic": diagnostics,
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint),
    }


def run_stages(cli, data, meta, head, teacher, variants):
    """Train selected stages and return centered VAL/TEST predictions.

    ``cli.output`` is the case output directory.  New stage directories are
    created under ``ablation_stages`` and cannot overwrite prior stage runs.
    Dependencies are fitted once per call and returned only when requested.
    ``meta`` should identify the frozen A0, preferably with ``A0_sha256``.
    """
    requested = _normalized_variants(variants)
    if requested != ("A0",):
        # Formal full-tensor discovery calls the individual reusable head
        # optimizer, never this historical scale/bias-supervised pipeline.
        from models.predictive_env.eiil_environment import require_legacy_eiil
        require_legacy_eiil()
    destination = getattr(cli, "output", None)
    if destination is None:
        destination = getattr(cli, "output_dir", None)
    if destination is None:
        raise ValueError("cli.output or cli.output_dir is required")
    output = Path(destination)
    meta = {} if meta is None else dict(meta)
    root = output / "ablation_stages"
    root.mkdir(parents=True, exist_ok=True)
    if requested == ("A0",):
        records = _validated_a0_only_data(data)
        provenance = {
            "A0_sha256": meta.get("A0_sha256"),
            "selection_split": None,
            "fit_split": None,
            "target_scale": "centered_dataset_scale_add_shift_before_TSLib_score",
            "training": "none_frozen_existing_checkpoint",
        }
        return {"A0": _result(
            {space: records[space]["a0"] for space in _EVALUATION},
            records, provenance=provenance)}
    settings = _stage_cli(cli, output)
    original = _head_state(head)
    records, initial_error = _validated_data(data, original)
    base_provenance = {
        "A0_sha256": meta.get("A0_sha256"),
        "A0_head_init_max_error": initial_error,
        "selection_split": settings.selection_split,
        "selection_protocol": ("TEST_SELECTED_EXPLORATORY_NOT_INDEPENDENT"
                               if settings.selection_split == "test" else "VAL_SELECTED_TEST_REPORT_ONLY"),
        "fit_split": "full_TRAIN_A",
        "target_scale": "centered_dataset_scale_add_shift_before_TSLib_score",
    }
    a0 = {space: records[space]["a0"] for space in ("A", "val", "test")}
    outputs = {}
    if "A0" in requested:
        outputs["A0"] = _result(a0, records, provenance={**base_provenance,
            "training": "none_frozen_existing_checkpoint"})

    need_predictive = any(name in requested for name in ("F03", "R3", "R3+F03", "R3trick"))
    if need_predictive:
        q, router_info = _router(settings, records, teacher, meta, "predictive",
                                 root / "predictive_router")
        router_checkpoint = router_info["checkpoint"]
    else:
        q = router_info = router_checkpoint = None

    need_f03 = any(name in requested for name in ("F03", "R3trick"))
    if need_f03:
        f03, f03_state, f03_info = _fit_safe_head(
            settings, records, q, original, root / "F03")
        if "F03" in requested:
            result = _result(f03, records,
                             checkpoints={"head": f03_info["checkpoint"],
                                          "router": router_checkpoint},
                             provenance={**base_provenance,
                                         "router_sha256": router_info["router_sha256"],
                                         "supervision_sha256": router_info["supervision_sha256"],
                                         "head_sha256": f03_info["checkpoint_sha256"]},
                             selection=f03_info["selected"])
            outputs["F03"] = result
            _persist_summary(root / "F03", result)
    else:
        f03 = f03_state = f03_info = None

    need_r3 = any(name in requested for name in ("R3", "R3+F03"))
    if need_r3:
        r3, r3_correction, r3_info = _fit_r3(
            settings, records, q, a0, root / "R3", "A0_no_F03")
        if "R3" in requested:
            result = _result(r3, records,
                             checkpoints={"r3": r3_info["checkpoint"],
                                          "router": router_checkpoint},
                             provenance={**base_provenance,
                                         "router_sha256": router_info["router_sha256"],
                                         "r3_sha256": r3_info["checkpoint_sha256"],
                                         "r3_input": "A0_forecast_plus_history_key"},
                             selection=r3_info["selected"])
            outputs["R3"] = result
            _persist_summary(root / "R3", result)
    else:
        r3 = r3_correction = r3_info = None

    if "R3+F03" in requested:
        reverse, reverse_state, reverse_info = _fit_safe_head(
            settings, records, q, original, root / "R3_plus_F03",
            fixed_correction=r3_correction)
        result = _result(reverse, records,
                         checkpoints={"frozen_r3": r3_info["checkpoint"],
                                      "head_after_r3": reverse_info["checkpoint"],
                                      "router": router_checkpoint},
                         provenance={**base_provenance,
                                     "router_sha256": router_info["router_sha256"],
                                     "frozen_r3_sha256": r3_info["checkpoint_sha256"],
                                     "head_sha256": reverse_info["checkpoint_sha256"],
                                     "head_fit_target": "Y_minus_fixed_R3_correction",
                                     "alpha_zero_recovers_pure_R3": True},
                         selection=reverse_info["selected"])
        outputs["R3+F03"] = result
        _persist_summary(root / "R3_plus_F03", result)

    if "R3trick" in requested:
        trick, trick_info = _fit_r3_trick(
            settings, records, q, f03, a0, root / "R3trick")
        result = _result(trick, records,
                         checkpoints={"r3_trick": trick_info["checkpoint"],
                                      "f03": f03_info["checkpoint"],
                                      "router": router_checkpoint},
                         provenance={**base_provenance,
                                     "router_sha256": router_info["router_sha256"],
                                     "f03_sha256": f03_info["checkpoint_sha256"],
                                     "r3_trick_sha256": trick_info["checkpoint_sha256"],
                                     "fit_target": trick_info["fit_target"],
                                     "selection_and_inference_anchor": trick_info[
                                         "selection_and_inference_anchor"],
                                     "F03_anchor_diagnostic": trick_info[
                                         "F03_anchor_diagnostic"]},
                         selection=trick_info["selected"])
        outputs["R3trick"] = result
        _persist_summary(root / "R3trick", result)

    if "shuffle" in requested:
        shuffle_root = root / "shuffle"
        shuffle_root.mkdir(parents=True, exist_ok=False)
        shuffle_q, shuffle_router = _router(
            settings, records, teacher, meta, "shuffled", shuffle_root / "router")
        _, shuffled_correction, shuffled_r3_info = _fit_r3(
            settings, records, shuffle_q, a0,
            shuffle_root / "R3", "A0_no_F03")
        shuffled_reverse, _, shuffled_head_info = _fit_safe_head(
            settings, records, shuffle_q, original,
            shuffle_root / "R3_plus_F03", fixed_correction=shuffled_correction)
        result = _result(shuffled_reverse, records,
                         checkpoints={"router": shuffle_router["checkpoint"],
                                      "frozen_r3": shuffled_r3_info["checkpoint"],
                                      "head_after_r3": shuffled_head_info["checkpoint"]},
                         provenance={**base_provenance,
                                     "control": "event_shuffled_TRAIN_teacher_q_seed_plus_91",
                                     "architecture": "frozen_pure_R3_then_F03_same_as_main",
                                     "historical_forward_shuffle_replaced": True,
                                     "test_inference_q_shuffled": False,
                                     "supervision_sha256": shuffle_router["supervision_sha256"],
                                     "router_sha256": shuffle_router["router_sha256"],
                                     "head_sha256": shuffled_head_info["checkpoint_sha256"],
                                     "r3_sha256": shuffled_r3_info["checkpoint_sha256"]},
                         selection={"r3": shuffled_r3_info["selected"],
                                    "head_after_r3": shuffled_head_info["selected"]})
        outputs["shuffle"] = result
        _persist_summary(shuffle_root, result)

    return outputs


_BUNDLE_KEYS = {
    "A0": (),
    "F03": ("head",),
    "R3": ("router", "r3"),
    "R3+F03": ("router", "frozen_r3", "head_after_r3"),
    "R3trick": ("router", "r3_trick"),
    "shuffle": ("router", "frozen_r3", "head_after_r3"),
}


def bundle_from_result(variant, result):
    """Pack small component states for publication without scratch paths.

    Save the returned mapping with ``torch.save``.  The bundle contains the
    exact frozen A0 hash and selected component weights, never feature caches,
    target arrays, predictions, or paths into disposable stage directories.
    """
    if variant not in _BUNDLE_KEYS:
        raise ValueError(f"unknown variant {variant}")
    provenance = dict(result["provenance"])
    a0_sha = provenance.get("A0_sha256")
    if not isinstance(a0_sha, str) or not a0_sha:
        raise ValueError("exact A0_sha256 required for a standalone bundle")
    components = {}
    hashes = {}
    for name in _BUNDLE_KEYS[variant]:
        path = Path(result["checkpoints"][name])
        from tools.fpem_tslib_data import load_trusted_checkpoint
        components[name] = load_trusted_checkpoint(path)
        hashes[name] = file_hash(path)
    expected = {
        "router": "router_sha256",
        "head": "head_sha256",
        "r3": "r3_sha256",
        "frozen_r3": "frozen_r3_sha256" if variant == "R3+F03" else "r3_sha256",
        "head_after_r3": "head_sha256",
        "r3_trick": "r3_trick_sha256",
    }
    for name, digest in hashes.items():
        advertised = provenance.get(expected[name])
        if advertised is not None and advertised != digest:
            raise ValueError(f"{name} checkpoint changed since stage completion")
    return {
        "schema": "fpem_ablation_stage_v1",
        "variant": variant,
        "A0_sha256": a0_sha,
        "components": components,
        "component_sha256": hashes,
        "selection": copy.deepcopy(result.get("selection", {})),
        "provenance": provenance,
    }


class BundlePredictor:
    """Load tiny selected components once, then predict any aligned split."""

    def __init__(self, bundle, *, a0_sha256, device="cpu"):
        if bundle.get("schema") != "fpem_ablation_stage_v1":
            raise ValueError("unsupported ablation bundle schema")
        if bundle.get("A0_sha256") != a0_sha256:
            raise ValueError("A0 checkpoint SHA does not match ablation bundle")
        self.variant = bundle["variant"]
        if self.variant not in _BUNDLE_KEYS:
            raise ValueError(f"unknown variant {self.variant}")
        components = bundle["components"]
        if any(name not in components for name in _BUNDLE_KEYS[self.variant]):
            raise ValueError("ablation bundle is missing a selected component")
        self.device = torch.device(device)
        self.head = (components["head"] if self.variant == "F03" else
                     components.get("head_after_r3"))
        self.router = None
        self.correction_state = None
        self.correction_model = None
        self.correction_dimensions = None
        if self.variant not in ("A0", "F03"):
            self.router = torch.nn.Sequential(
                torch.nn.Linear(64, 32), torch.nn.Tanh(), torch.nn.Linear(32, 3)
            )
            self.router.load_state_dict(components["router"])
            self.router.eval()
            correction_name = "r3_trick" if self.variant == "R3trick" else (
                "r3" if self.variant == "R3" else "frozen_r3")
            self.correction_state = components[correction_name]

    def predict(self, record):
        """Return centered prediction; never inspect y or future timestamps."""
        a0 = np.asarray(record["a0"], dtype=np.float32)
        if a0.ndim != 2 or not np.isfinite(a0).all():
            raise ValueError("record a0 must be finite [N,H]")
        if self.variant == "A0":
            return a0.copy()
        if self.variant == "F03":
            prediction = forecast(record, self.head)
        else:
            key = np.asarray(record["key"], dtype=np.float32)
            if key.shape != (len(a0), 64) or not np.isfinite(key).all():
                raise ValueError("record key must be finite [N,64]")
            q = route(self.router, key)
            design = correction_design(a0, key)
            dimensions = (design.shape[1], a0.shape[1])
            if self.correction_model is None:
                self.correction_model = EnvironmentLinearCorrection(*dimensions).to(self.device)
                self.correction_model.load_state_dict(self.correction_state)
                self.correction_model.eval()
                self.correction_dimensions = dimensions
            elif self.correction_dimensions != dimensions:
                raise ValueError("record dimensions differ from loaded correction model")
            correction, _ = predict_variation(
                self.correction_model, design, q, self.device)
            if self.variant in ("R3", "R3trick"):
                prediction = a0 + correction
            else:
                prediction = forecast(record, self.head) + correction
        output = np.asarray(prediction, dtype=np.float32)
        if output.shape != a0.shape or not np.isfinite(output).all():
            raise ValueError("bundle prediction shape/nonfiniteness error")
        return output


def predict_from_bundle(bundle, record, *, a0_sha256, device="cpu"):
    """One-shot bundle inference; use BundlePredictor for repeated batches."""
    return BundlePredictor(bundle, a0_sha256=a0_sha256, device=device).predict(record)

