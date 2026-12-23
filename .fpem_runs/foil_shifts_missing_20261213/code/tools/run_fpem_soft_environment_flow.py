#!/usr/bin/env python3
"""Local frozen-point residual Flow ablations with fail-closed OOF exports.

No server, backbone fitting, residual export, or interval calibration is done
here. See docs/soft_environment_flow.md for the deliberately strict manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.predictive_env.soft_environment_flow import (
    MODES as SOFTENV_MODES, SoftEnvironmentResidualFlow)
from models.predictive_env.complementary_residual_modulation import (
    MODES as COMPLEMENTARY_MODES, ComplementaryResidualFlow)
from models.predictive_env.environment_mixture_flow import EnvironmentMixtureResidualFlow
from models.predictive_env.environment_gaussian_prior_flow import (
    EnvironmentGaussianPriorFlow, fit_environment_gaussian_prior)
from models.predictive_env.residual_difference.condition import ResidualDifferenceCondition
from tools.fpem_flow_evaluation import (distribution_scores, MixtureUncertaintyRecorder,
                                        SOFT_MIXTURE_SAMPLING,
                                        GAUSSIAN_PRIOR_SAMPLING,
                                        GAUSSIAN_PRIOR_TEST_DRAWS,
                                        evaluate_gaussian_prior_batches)
from utils.fpem_evaluation import ForecastMetricAccumulator


COMPONENTS = ("A0", "router", "F03", "R3", "preprocessing")
DATA_ARRAYS = ("condition", "point", "invariant", "truth", "scale", "q", "experts")
INDEX_ARRAYS = ("sample_start", "sample_end", "source_training_end", "fold_id")
UNITS = ("dataset_standardized", "physical")
SCORE_NAMES = ("CRPS", "WIS", "PICP_95", "MPIW_95", "EnergyScore",
               "mean_MSE", "mean_MAE", "sample_std_mean", "sample_diversity")
INTERVAL_NOTE = ("Uncalibrated 95% central predictive intervals estimated from samples; "
                 "not statistical confidence intervals, with no coverage guarantee.")
U_MODES = ("u_condition", "complementary_u")
CHECKPOINT_KINDS = {"softenv": "soft_environment_residual_flow",
                    "complementary": "complementary_residual_flow",
                    "environment_mixture": "environment_mixture_residual_flow",
                    "environment_gaussian_prior": "environment_gaussian_prior_flow"}
POINT_MODEL_IDS = {"softenv": "EIIL3_F03_R3",
                   "complementary": "EIIL3_F03_R3",
                   "environment_mixture": "EIIL3_IDENTITY_F03_ENTROPY_R3",
                   "environment_gaussian_prior": "EIIL3_IDENTITY_F03_ENTROPY_R3"}
MIXTURE_MODES = ("mixture",)
GAUSSIAN_PRIOR_MODES = ("gaussian_prior",)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def system_digest(components):
    """Identity independent of artifact location and temporal metadata."""
    return canonical_hash({name: record["sha256"]
                           for name, record in components.items()})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name):
    require(type(value) is int, name + " must be an integer")
    return value


def local_file(root, relative):
    require(isinstance(relative, str) and relative, "artifact path must be a string")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        raise ValueError("artifact path escapes the input directory: " + relative)
    require(path.is_file(), "missing input file: " + str(path))
    return path


def checked_file(root, relative, digest, cache):
    require(isinstance(digest, str) and len(digest) == 64 and
            all(char in "0123456789abcdef" for char in digest),
            "expected a lowercase SHA256 for " + str(relative))
    path = local_file(root, relative)
    if path not in cache:
        cache[path] = sha256_file(path)
    require(cache[path] == digest, "SHA256 mismatch: " + relative)
    return path


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        result = json.load(stream)
    require(isinstance(result, dict), "JSON object required: " + str(path))
    return result


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ArraySplit:
    def __init__(self, name, arrays, metadata=None, *, fields=DATA_ARRAYS):
        self.name, self.arrays = name, arrays
        self.metadata = metadata or {}
        self.size = len(arrays["point"])
        self.fields = fields

    def batches(self, batch_size, device, order=None):
        order = np.arange(self.size) if order is None else order
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset + batch_size]
            # Copy only this batch: mmap inputs stay read-only and off the GPU.
            batch = {key: torch.from_numpy(np.array(self.arrays[key][indices],
                     dtype=np.float32, copy=True)).to(device).detach()
                     for key in self.fields}
            if "reliability" in self.arrays:
                value = torch.from_numpy(np.array(self.arrays["reliability"][indices],
                         dtype=np.float32, copy=True)).to(device).detach()
                if value.ndim == 3:
                    value = value[:, None].expand(-1, batch["point"].shape[2], -1, -1)
                batch["reliability"] = value
            if "support" in self.arrays:
                value = torch.from_numpy(np.array(self.arrays["support"][indices],
                         dtype=np.float32, copy=True)).to(device).detach()
                if value.ndim == 2:
                    value = value[:, None].expand(-1, batch["point"].shape[2], -1)
                batch["support"] = value
            if "shuffled_modulation" in self.arrays:
                batch["shuffled_modulation"] = torch.from_numpy(np.array(
                    self.arrays["shuffled_modulation"][indices], dtype=np.float32,
                    copy=True)).to(device).detach()
            yield batch


def sample_level_q(q):
    """Accept [N,K], or an exactly channel-broadcast legacy [N,C,K]."""
    if q.ndim == 3:
        require((q[:, 1:, :] == q[:, :1, :]).all(),
                "mixture q [N,C,K] must be exactly identical across channels")
        q = q[:, 0, :]
    require(q.ndim == 2, "mixture q must be sample-level [N,K]")
    require(np.isfinite(q).all() and (q >= 0).all() and (q <= 1).all() and
            np.allclose(q.sum(-1), 1, rtol=0, atol=1e-5),
            "mixture q must be a categorical [N,K] with no NULL mass")
    return q / q.sum(-1, keepdims=True)


def sample_level_q_torch(q):
    if q.ndim == 3:
        require(bool(torch.equal(q, q[:, :1, :].expand_as(q))),
                "mixture q must be exactly identical across channels")
        q = q[:, 0]
    require(q.ndim == 2 and bool(torch.isfinite(q).all()) and
            bool(torch.allclose(q.sum(-1), torch.ones_like(q[:, 0]),
                                rtol=0, atol=1e-5)),
            "mixture q must be sample-level [B,K] with no NULL mass")
    return q / q.sum(-1, keepdim=True)


def validate_shapes(arrays, dimensions, split, family="softenv"):
    n = arrays["point"].shape[0]
    t, c, d, k, p = (dimensions[key] for key in
                      ("pred_len", "channels", "dim", "environments", "patch_len"))
    require(n > 0 and t >= 2, split + ": nonempty data and pred_len >= 2 required")
    shapes = {"point": (n, t, c), "invariant": (n, t, c), "truth": (n, t, c),
              "scale": (n, 1, c), "experts": (n, c, k, t),
              "condition": (n, c, math.ceil(t / p), d)}
    if family in ("environment_mixture", "environment_gaussian_prior"):
        require(arrays["q"].shape in ((n, k), (n, c, k)),
                split + "/q: expected [N,K] or [N,C,K] broadcast exactly")
        require(arrays["q"].dtype.kind == "f", split + "/q must be floating")
    else:
        shapes["q"] = (n, c, k)
    for name, expected in shapes.items():
        require(arrays[name].shape == expected,
                "%s/%s: expected %s, got %s" % (split, name, expected, arrays[name].shape))
        require(arrays[name].dtype.kind == "f", split + "/" + name + " must be floating")
    for name in INDEX_ARRAYS:
        require(arrays[name].shape == (n,) and arrays[name].dtype.kind in "iu",
                split + "/" + name + " must be integer [N]")
    if "support" in arrays:
        require(arrays["support"].shape in ((n, k), (n, c, k)),
                split + "/support must be [N,K] or [N,C,K]")
    if "reliability" in arrays:
        require(arrays["reliability"].shape in ((n, k, t), (n, c, k, t)),
                split + "/reliability must be [N,K,T] or [N,C,K,T]")
    for offset in range(0, n, 128):
        sl = slice(offset, offset + 128)
        for name in DATA_ARRAYS + ("support", "reliability"):
            if name in arrays:
                require(arrays[name].dtype.kind == "f" and
                        np.isfinite(arrays[name][sl]).all(),
                        split + "/" + name + " must be finite floating values")
        require((arrays["scale"][sl] > 0).all(), split + ": scale must be positive")
        q = arrays["q"][sl]
        if family in ("environment_mixture", "environment_gaussian_prior"):
            sample_level_q(q)
        else:
            require((q >= 0).all() and (q <= 1).all() and (q.sum(-1) <= 1.00001).all(),
                    split + ": q must be history-router probabilities, sum <= 1")
        if "support" in arrays:
            require((arrays["support"][sl] >= 0).all(), split + ": negative support")
        if "reliability" in arrays:
            rel = arrays["reliability"][sl]
            require((rel >= 0).all() and (rel <= 1).all(), split + ": reliability outside [0,1]")


def load_exports(directory, require_full_test=False, family=None):
    root = Path(directory).resolve()
    meta = read_json(root / "manifest.json")
    require(meta.get("format_version") == 1, "manifest format_version must be 1")
    require(meta.get("prediction_units") in UNITS,
            "prediction_units must be dataset_standardized or physical, never window_normalized")
    require(meta.get("training_protocol") == "whole_point_system_forward_oof",
            "TRAIN requires whole_point_system_forward_oof, including A0")
    require(meta.get("q_source") == "history_router", "teacher-q/future-q is forbidden")
    require(meta.get("condition_source") == "history_only" and
            meta.get("scale_source") == "history_only", "context and scale must be history-only")
    point_system = meta.get("point_system", {})
    if family is None:
        require(point_system.get("model_id") in set(POINT_MODEL_IDS.values()),
                "unsupported frozen point-system model_id")
        family = ("environment_mixture" if point_system["model_id"] ==
                  POINT_MODEL_IDS["environment_mixture"] else "softenv")
    require(family in POINT_MODEL_IDS and
            point_system.get("model_id") == POINT_MODEL_IDS[family],
            "point-system model_id does not match the requested Flow family")
    cache = {}
    schema_path = checked_file(root, point_system.get("schema_path"),
                               point_system.get("schema_sha256"), cache)
    schema = read_json(schema_path)
    require(schema.get("model_id") == point_system["model_id"] and
            schema.get("prediction_units") == meta["prediction_units"],
            "point schema model identity/units mismatch")
    dimensions = schema.get("dimensions", {})
    for key in ("pred_len", "channels", "dim", "environments", "patch_len"):
        require(integer(dimensions.get(key), "dimensions." + key) > 0,
                "dimensions must be positive")
    require(schema.get("expert_semantics") == "additive_correction_in_prediction_units",
            "experts must be corrections in the same units as point")
    require(schema.get("scale_semantics") == "positive_history_scale_in_prediction_units",
            "scale schema must declare positive history-only scale in prediction units")
    optional = meta.get("optional_arrays", [])
    require(isinstance(optional, list) and len(optional) == len(set(optional)) and
            set(optional).issubset({"support", "reliability"}), "invalid optional_arrays")
    required_components = set(COMPONENTS) | set(optional)
    require(set(meta.get("oof_scope", [])) == required_components,
            "oof_scope must cover the whole point system, preprocessing, and optional statistics")
    if "support" in optional:
        require(meta.get("support_semantics") == "effective_independent_prefix_events",
                "support must count effective independent prefix events, not overlapping windows")
    result, provenance = {}, {"manifest": meta, "splits": {}}
    previous_end = None
    frozen_components = None
    for split in ("train", "val", "test"):
        split_meta = read_json(root / split / "manifest.json")
        for key, expected in (("split", split), ("model_id", point_system["model_id"]),
                              ("schema_sha256", point_system["schema_sha256"]),
                              ("prediction_units", meta["prediction_units"]),
                              ("q_source", "history_router")):
            require(split_meta.get(key) == expected, split + ": mismatch in " + key)
        arrays = {}
        names = DATA_ARRAYS + INDEX_ARRAYS + tuple(optional)
        require(set(split_meta.get("file_sha256", {})) == set(name + ".npy" for name in names),
                split + ": file_sha256 must cover exactly all declared arrays")
        for name in names:
            path = checked_file(root, split + "/" + name + ".npy",
                                split_meta["file_sha256"][name + ".npy"], cache)
            arrays[name] = np.load(str(path), mmap_mode="r", allow_pickle=False)
        validate_shapes(arrays, dimensions, split, family)
        start, end, source_end, fold_ids = (arrays[name] for name in INDEX_ARRAYS)
        lower = integer(split_meta.get("bounds", {}).get("start"), split + ".bounds.start")
        upper = integer(split_meta.get("bounds", {}).get("end"), split + ".bounds.end")
        require(lower < upper and (start >= lower).all() and (end <= upper).all(),
                split + ": forecast windows outside declared bounds")
        require((end - start == dimensions["pred_len"]).all(),
                split + ": sample_end must be exclusive sample_start + pred_len")
        require((start[1:] > start[:-1]).all(), split + ": starts must be strictly increasing")
        require((source_end < start).all(), split + ": source_training_end leaks into forecast")
        # TSLib evaluates every rolling forecast origin. Overlap *within*
        # a fixed evaluation split is legitimate; TRAIN prefix/OOF cutoffs,
        # distinct split boundaries, and folds remain strictly purged.
        if not require_full_test and split != "train":
            require((start[1:] >= end[:-1]).all(), split + ": purge overlapping evaluation windows")
        if require_full_test and split == "test":
            require(int(start[0]) == lower and int(end[-1]) == upper
                    and np.all(np.diff(start) == 1),
                    "TEST must contain every stride-one forecast origin")
        if previous_end is not None:
            require(previous_end <= int(start.min()), "forecast windows overlap across splits")
        previous_end = int(end.max())
        folds = split_meta.get("folds", [])
        require(isinstance(folds, list) and folds, split + ": missing fold provenance")
        ids = [integer(fold.get("id"), "fold.id") for fold in folds]
        require(len(set(ids)) == len(ids) and set(ids) == set(map(int, np.unique(fold_ids))),
                split + ": folds must exactly cover row fold_id values")
        if split != "train":
            require(len(folds) == 1, split + ": evaluation must use one frozen point system")
        fold_windows = []
        for fold in folds:
            components = fold.get("components", {})
            require(set(components) == required_components,
                    split + ": fold components do not cover whole upstream pipeline")
            cutoffs = []
            for component, record in components.items():
                require(record.get("selection_data") == "train_prefix",
                        split + "/" + component + ": all upstream selection must be TRAIN-prefix only")
                fit_end = integer(record.get("fit_end"), component + ".fit_end")
                selection_end = integer(record.get("selection_end"), component + ".selection_end")
                checked_file(root, record.get("artifact"), record.get("sha256"), cache)
                cutoffs.extend((fit_end, selection_end))
            require(fold.get("system_sha256") == system_digest(components),
                    split + ": point-system component hash mismatch")
            mask = fold_ids == fold["id"]
            cutoff = max(cutoffs)
            require((source_end[mask] == cutoff).all(),
                    split + ": source_training_end must equal max upstream fit/selection cutoff")
            require(cutoff < int(start[mask].min()), split + ": fold is not whole-system forward OOF")
            fold_windows.append((int(start[mask].min()), int(end[mask].max())))
            if split != "train":
                require(fold["system_sha256"] == point_system.get("frozen_system_sha256"),
                        split + ": frozen point system hash mismatch")
                if frozen_components is None:
                    frozen_components = components
                else:
                    require(components == frozen_components,
                            "VAL and TEST must use exactly the same frozen components/cutoffs")
        fold_windows.sort()
        require(all(left[1] <= right[0] for left, right in zip(fold_windows, fold_windows[1:])),
                split + ": purge forecasts crossing TRAIN OOF fold boundaries")
        result[split] = ArraySplit(split, arrays, split_meta)
        provenance["splits"][split] = split_meta
    require(max(record[key] for record in frozen_components.values()
                for key in ("fit_end", "selection_end")) <
            result["val"].metadata["bounds"]["start"],
            "frozen upstream pipeline must be fixed before the VAL boundary")
    provenance["source_fingerprint"] = canonical_hash(provenance)
    provenance["validation_note"] = (
        "Hashes, schema, cutoffs, scope declarations, and purge checks passed. "
        "Manifest assertions do not independently prove how external artifacts were fitted.")
    return result, dimensions, provenance


def synthetic_exports(seed, family="softenv"):
    """Tiny CPU plumbing fixture only; these numbers have no scientific meaning."""
    rng = np.random.RandomState(seed)
    dimensions = dict(pred_len=8, channels=2, dim=8, environments=3, patch_len=4)
    splits = {}
    for name, n in (("train", 24), ("val", 8), ("test", 8)):
        point = rng.normal(size=(n, 8, 2)).astype(np.float32)
        scale = rng.uniform(.5, 1.5, size=(n, 1, 2)).astype(np.float32)
        q = (rng.dirichlet(np.ones(3), size=n).astype(np.float32)
             if family in ("environment_mixture", "environment_gaussian_prior") else
             rng.dirichlet(np.ones(4), size=(n, 2)).astype(np.float32)[..., :3])
        experts = (.2 * rng.normal(size=(n, 2, 3, 8))).astype(np.float32)
        reliability = rng.uniform(.2, 1., size=(n, 3, 8)).astype(np.float32)
        expanded_q = q[:, None, :] if q.ndim == 2 else q
        weights = expanded_q[..., None] * reliability[:, None]
        invariant = point - (weights * experts).sum(2).transpose(0, 2, 1)
        arrays = dict(point=point, invariant=invariant,
                      truth=point + scale * rng.normal(size=point.shape).astype(np.float32),
                      scale=scale, q=q, experts=experts,
                      condition=rng.normal(size=(n, 2, 2, 8)).astype(np.float32),
                      support=np.tile(np.array([0., 8., 16.], np.float32), (n, 1)),
                      reliability=reliability)
        splits[name] = ArraySplit(name, arrays)
    provenance = {"smoke_test": True, "scientific_result": False,
                  "prediction_units": "synthetic_arbitrary_units", "seed": seed,
                  "note": "Synthetic CPU plumbing check only; no real OOF or coverage evidence."}
    provenance["source_fingerprint"] = canonical_hash(provenance)
    return splits, dimensions, provenance


def context(batch):
    result = {"q": batch["q"], "invariant_prediction": batch["invariant"],
              "expert_corrections": batch["experts"]}
    result.update({key: batch[key] for key in ("support", "reliability") if key in batch})
    return result


def model_from_config(family, config):
    if family == "softenv":
        return SoftEnvironmentResidualFlow(**config)
    if family == "environment_mixture":
        require(config.get("mode") == "mixture", "mixture family has one mode only")
        return EnvironmentMixtureResidualFlow(**{key: value for key, value in config.items()
                                                  if key != "mode"})
    if family == "environment_gaussian_prior":
        require(config.get("mode") == "gaussian_prior",
                "Gaussian-prior family has one mode only")
        return EnvironmentGaussianPriorFlow(**{
            key: value for key, value in config.items() if key != "mode"})
    adapter = (ResidualDifferenceCondition(1, config["dim"], config["patch_len"])
               if config["mode"] in U_MODES else None)
    return ComplementaryResidualFlow(u_condition_adapter=adapter, **config)


def complementary_context(batch):
    result = {"q": batch["q"], "invariant_prediction": batch["invariant"],
              "expert_corrections": batch["experts"]}
    if "reliability" in batch:
        result["reliability"] = batch["reliability"]
    return result


def model_context(model, batch):
    if isinstance(model, (EnvironmentMixtureResidualFlow, EnvironmentGaussianPriorFlow)):
        return {"q": sample_level_q_torch(batch["q"])}
    if isinstance(model, SoftEnvironmentResidualFlow):
        return context(batch)
    result = complementary_context(batch)
    if model.mode in U_MODES:
        details = model.modulation_details(batch["point"], batch["scale"], **result)
        result["u_features"] = details["normalized_disagreement"]
    if model.mode == "shuffled_modulation":
        result["shuffled_modulation"] = batch["shuffled_modulation"]
    return result


def mixture_train_statistics(split):
    """Full TRAIN N_e from validated sample-level q, never mini-batch mass."""
    mass = np.zeros(split.arrays["q"].shape[-1], dtype=np.float64)
    for start in range(0, split.size, 4096):
        mass += sample_level_q(split.arrays["q"][start:start + 4096]).sum(
            axis=0, dtype=np.float64)
    require((mass >= 0).all() and np.isclose(mass.sum(), split.size,
                                          rtol=1e-6, atol=1e-3),
            "full TRAIN environment masses must be nonnegative and sum to N")
    return {"train_size": split.size,
            "train_environment_mass": mass.tolist(),
            "train_environment_prevalence": (mass / split.size).tolist(),
            "zero_support_environments": np.flatnonzero(mass==0).tolist()}


PRIOR_BUFFER_NAMES = ("prior_mean", "prior_variance", "prior_mass",
                      "prior_fitted", "prior_eps", "prior_train_size",
                      "prior_units_code", "prior_variance_floor")


def prior_buffer_sha256(state_dict):
    """Hash the frozen fitted prior as stored in a checkpoint, not float64 fit input."""
    digest = hashlib.sha256()
    for name in PRIOR_BUFFER_NAMES:
        require(name in state_dict, "missing fitted Gaussian-prior buffer: " + name)
        value = state_dict[name].detach().cpu().contiguous().numpy()
        digest.update(name.encode("ascii") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(value.shape).encode("ascii") + b"\0")
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def fit_gaussian_prior_once(model, train, provenance, variance_floor):
    """Fit only validated TRAIN truth-point residuals via chunked two-pass stats."""
    prior = fit_environment_gaussian_prior(
        train.arrays, source_split="train", chunk_size=4096,
        variance_floor=variance_floor,
        prediction_units=prediction_units(provenance))
    require(int(prior["train_size"]) == train.size and
            prior["source_split"] == "train" and
            prior["prediction_units"] == prediction_units(provenance),
            "Gaussian prior must come from the validated TRAIN split")
    model.set_prior(prior)
    train_hashes = (provenance.get("splits", {}).get("train", {})
                    .get("file_sha256", {}))
    if not provenance.get("smoke_test"):
        require(all(key in train_hashes for key in ("point.npy", "truth.npy", "q.npy")),
                "missing hashed TRAIN point/truth/q prior sources")
    metadata = dict(
        format_version=1, kind="frozen_environment_gaussian_prior",
        fit_split="train", fit_passes=2, fit_scope="validated_TRAIN_only",
        scientific_result=not provenance.get("smoke_test", False),
        source_fingerprint=provenance["source_fingerprint"],
        source_array_sha256={key: train_hashes[key] for key in
                             ("point.npy", "truth.npy", "q.npy") if key in train_hashes},
        point_system_model_id=(provenance.get("manifest", {})
                               .get("point_system", {}).get("model_id")),
        residual_definition="truth_minus_frozen_point_in_prediction_units",
        prediction_units=prediction_units(provenance),
        train_size=train.size,
        train_environment_mass=np.asarray(prior["mass"], dtype=np.float64).tolist(),
        variance_floor=float(prior["variance_floor"]),
        prior_shape=list(np.asarray(prior["mean"]).shape),
        prior_buffer_sha256=prior_buffer_sha256(model.state_dict()),
    )
    return metadata


def verify_gaussian_prior_checkpoint(checkpoint, provenance, variance_floor):
    """Report-only check of embedded prior buffers and recorded TRAIN source."""
    metadata = checkpoint.get("prior_metadata")
    require(isinstance(metadata, dict) and metadata.get("format_version") == 1 and
            metadata.get("kind") == "frozen_environment_gaussian_prior",
            "checkpoint has no fitted Gaussian-prior metadata")
    require(metadata.get("fit_split") == "train" and
            metadata.get("source_fingerprint") == provenance["source_fingerprint"] and
            metadata.get("prediction_units") == prediction_units(provenance) and
            math.isclose(metadata.get("variance_floor", float("nan")),
                         variance_floor, rel_tol=1e-6, abs_tol=1e-12),
            "checkpoint Gaussian prior source, units, or floor differ")
    require(checkpoint.get("prior_metadata_digest") == canonical_hash(metadata) and
            metadata.get("prior_buffer_sha256") == prior_buffer_sha256(
                checkpoint["state_dict"]),
            "checkpoint Gaussian-prior metadata/buffer hash mismatch")
    require(bool(checkpoint["state_dict"]["prior_fitted"].item()),
            "checkpoint Gaussian prior is not fitted")
    return metadata


def write_mixture_residual_bank(split, output, provenance, statistics):
    """Stream one real OOF residual bank; never create one copy per e."""
    require(not provenance.get("smoke_test"),
            "synthetic smoke data cannot be saved as an OOF residual bank")
    bank = output / "train_residual_bank"
    bank.mkdir()
    point = split.arrays["point"]
    truth = split.arrays["truth"]
    n, t, c = point.shape
    k = split.arrays["q"].shape[-1]
    residual = np.lib.format.open_memmap(bank / "residual.npy", mode="w+",
                                         dtype=np.result_type(point.dtype, truth.dtype),
                                         shape=(n, t, c))
    q_map = np.lib.format.open_memmap(bank / "q.npy", mode="w+",
                                      dtype=split.arrays["q"].dtype, shape=(n, k))
    sample_id = np.lib.format.open_memmap(bank / "sample_id.npy", mode="w+",
                                          dtype=np.int64, shape=(n,))
    for start in range(0, n, 256):
        sl = slice(start, min(start + 256, n))
        residual[sl] = truth[sl] - point[sl]
        q_map[sl] = sample_level_q(split.arrays["q"][sl])
        sample_id[sl] = split.arrays["sample_start"][sl]
    for array in (residual, q_map, sample_id):
        array.flush()
    del residual, q_map, sample_id
    names = ("residual.npy", "q.npy", "sample_id.npy")
    manifest = dict(format_version=1, kind="shared_full_residual_train_bank",
                    scientific_result=True, train_oof=True,
                    residual_definition="truth_minus_frozen_point",
                    residual_shape=[n, t, c], q_shape=[n, k],
                    sample_id_semantics="absolute_sample_start_forecast_origin",
                    prediction_units=prediction_units(provenance),
                    point_system_model_id=provenance["manifest"]["point_system"]["model_id"],
                    source_fingerprint=provenance["source_fingerprint"],
                    train_size=statistics["train_size"],
                    train_environment_mass=statistics["train_environment_mass"],
                    q_normalization="row_normalized_after_strict_categorical_validation",
                    condition_copies=0,
                    file_sha256={name: sha256_file(bank / name) for name in names})
    write_json(bank / "manifest.json", manifest)
    return {"path": str(bank.resolve()),
            "manifest_sha256": sha256_file(bank / "manifest.json"),
            "shape": [n, t, c], "sample_id_semantics": manifest["sample_id_semantics"]}


@torch.no_grad()
def prepare_modulation(splits, config, modes, batch_size, device, seed, smoke_test):
    """Check the frozen point identity and prepare a causal shuffled control."""
    probe = model_from_config("complementary", dict(config, mode="complementary")).to(device)
    shuffle = "shuffled_modulation" in modes
    audit = {}
    donor_arrays = {}
    for split_name, split in splits.items():
        factor = (np.empty((split.size, config["pred_len"],
                            split.arrays["point"].shape[2]), dtype=np.float32)
                  if shuffle else None)
        offset = 0
        maximum_gap = 0.
        for batch in split.batches(batch_size, device):
            details = probe.modulation_details(batch["point"], batch["scale"],
                                                **complementary_context(batch))
            maximum_gap = max(maximum_gap, float(details["identity_gap"].abs().max()))
            if shuffle:
                n = len(batch["point"])
                factor[offset:offset + n] = details["modulation"].cpu().numpy()
                offset += n
        record = {"identity_gap_max": maximum_gap}
        if shuffle:
            require(offset == split.size, split_name + ": incomplete modulation factors")
            if "sample_start" in split.arrays:
                starts = np.asarray(split.arrays["sample_start"], dtype=np.int64)
                ends = np.asarray(split.arrays["sample_end"], dtype=np.int64)
            else:  # Synthetic smoke fixture has independent, consecutive events.
                starts = np.arange(split.size, dtype=np.int64) * config["pred_len"]
                ends = starts + config["pred_len"]
            # Only an earlier, non-overlapping event may donate its scale factor.
            eligible = np.searchsorted(ends, starts, side="right")
            require(np.all(eligible <= np.arange(split.size)),
                    split_name + ": invalid chronological shuffle boundaries")
            rng = np.random.RandomState(seed + {"train": 101, "val": 102, "test": 103}[split_name])
            donors = np.array([rng.randint(limit) if limit else row
                               for row, limit in enumerate(eligible)], dtype=np.int64)
            changed = int((donors != np.arange(split.size)).sum())
            if not smoke_test and split_name in ("val", "test"):
                require(changed > 0, split_name +
                        ": shuffled control has no earlier non-overlapping donor events")
            split.arrays["shuffled_modulation"] = np.ascontiguousarray(factor[donors])
            donor_arrays[split_name] = donors
            record.update(donor_indices_file="shuffle_donors_%s.npy" % split_name,
                          donor_array_sha256=hashlib.sha256(donors.tobytes()).hexdigest(),
                          earlier_nonoverlapping_donors=changed,
                          self_donors=split.size - changed, rows=split.size,
                          control_available=changed > 0,
                          donor_rule="seeded earlier row with sample_end <= target sample_start; self only if none")
        audit[split_name] = record
    return audit, donor_arrays


@torch.no_grad()
def retrospective_clarity_audit(splits, config, batch_size, device):
    """Fixed bins for a diagnostic read only after all model selection is done."""
    probe = model_from_config("complementary", dict(config, mode="complementary")).to(device)
    edges = np.linspace(0., 1., 6)
    report = {"note": "Retrospective diagnostic only; never used for epoch, LR, or lambda selection.",
              "bins": edges.tolist(), "splits": {}}
    for split_name, split in splits.items():
        counts = np.zeros(5, dtype=np.int64)
        clarity_sums = np.zeros(5, dtype=np.float64)
        error_sums = np.zeros(5, dtype=np.float64)
        scaled_error_sums = np.zeros(5, dtype=np.float64)
        for batch in split.batches(batch_size, device):
            details = probe.modulation_details(batch["point"], batch["scale"],
                                                **complementary_context(batch))
            clarity = details["clarity"].cpu().numpy().ravel()
            error = (batch["truth"] - batch["point"]).abs().cpu().numpy().ravel()
            scaled_error = ((batch["truth"] - batch["point"]).abs()
                            / batch["scale"]).cpu().numpy().ravel()
            index = np.minimum(np.searchsorted(edges, clarity, side="right") - 1, 4)
            counts += np.bincount(index, minlength=5)
            clarity_sums += np.bincount(index, weights=clarity, minlength=5)
            error_sums += np.bincount(index, weights=error, minlength=5)
            scaled_error_sums += np.bincount(index, weights=scaled_error, minlength=5)
        report["splits"][split_name] = {
            "rows": split.size, "point_observations": int(counts.sum()),
            "mean_absolute_point_error": float(error_sums.sum() / counts.sum()),
            "mean_absolute_error_in_history_scales": float(
                scaled_error_sums.sum() / counts.sum()),
            "by_clarity_bin": [
                {"lower": float(edges[i]), "upper": float(edges[i + 1]),
                 "count": int(counts[i]),
                 "mean_clarity": (float(clarity_sums[i] / counts[i]) if counts[i] else None),
                 "mean_absolute_point_error": (float(error_sums[i] / counts[i])
                                               if counts[i] else None),
                 "mean_absolute_error_in_history_scales": (
                     float(scaled_error_sums[i] / counts[i]) if counts[i] else None)}
                for i in range(5)]}
    return report


@torch.no_grad()
def sample_model(model, batch, samples, generator, chunk_size, steps):
    if isinstance(model, (EnvironmentMixtureResidualFlow, EnvironmentGaussianPriorFlow)):
        return model.sample(batch["condition"], batch["point"],
                            torch.ones_like(batch["scale"]),
                            sample_level_q_torch(batch["q"]), samples, generator,
                            chunk_size=chunk_size, steps=steps)
    return model.sample(batch["condition"], batch["point"], batch["scale"],
                        samples, generator, chunk_size, steps,
                        **model_context(model, batch))


@torch.no_grad()
def evaluate(model, split, device, batch_size, samples, chunk_size, steps, seed,
             uncertainty_path=None, *, test=False, sample_path=None):
    if isinstance(model, EnvironmentGaussianPriorFlow):
        return evaluate_gaussian_prior_batches(
            model, split, device, batch_size, samples, chunk_size, steps, seed,
            test=test, sample_path=sample_path)
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    sums = {key: 0. for key in SCORE_NAMES}
    sums["invariant_MSE"] = 0.
    point_evaluator = ForecastMetricAccumulator()
    weighted = isinstance(model, EnvironmentMixtureResidualFlow)
    uncertainty = MixtureUncertaintyRecorder(split.arrays, uncertainty_path) if weighted else None
    coverage, width, count = None, None, 0
    for batch in split.batches(batch_size, device):
        result = sample_model(model, batch, samples, generator, chunk_size, steps)
        scores = distribution_scores(result, batch["truth"], batch["point"], weighted=weighted)
        n = len(batch["point"])
        for key in SCORE_NAMES:
            sums[key] += float(scores[key]) * n
        # Exports are already in the manifest's prediction_units. The sample
        # tensor is [B,S,H,C]; the shared evaluator expects [S,B,H,C].
        point_evaluator.update(batch["point"].cpu().numpy(), batch["truth"].cpu().numpy(),
            None if weighted else result["y_samples"].movedim(1, 0).cpu().numpy())
        if uncertainty is not None:
            uncertainty.add(result)
        sums["invariant_MSE"] += float((batch["invariant"] - batch["truth"]).square().mean()) * n
        cov = scores["coverage_per_horizon"].cpu().double() * n
        wid = scores["width_per_horizon"].cpu().double() * n
        coverage = cov if coverage is None else coverage + cov
        width = wid if width is None else width + wid
        count += n
    metrics = {key: value / count for key, value in sums.items()}
    shared = point_evaluator.result()
    metrics.update(CRPS=metrics["CRPS"] if weighted else shared["crps"], point_MSE=shared["mse"],
                   point_MAE=shared["mae"])
    require(all(math.isfinite(value) for value in metrics.values()), "nonfinite evaluation metric")
    metrics.update(rows=count, coverage_per_horizon=(coverage / count).tolist(),
                   width_per_horizon=(width / count).tolist(), num_samples=samples * model.environments if weighted else samples,
                   steps=steps, interval_note=INTERVAL_NOTE)
    if uncertainty is not None:
        metrics.update(samples_per_environment=samples, uncertainty=uncertainty.finish(),
                       sampling_protocol=SOFT_MIXTURE_SAMPLING,
                       CRPS_definition="weighted_empirical_distribution")
    return metrics


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def load_checkpoint(path):
    # Torch 1.10 compatibility: use only checkpoints created by a trusted runner.
    payload = torch.load(str(path), map_location="cpu")
    require(isinstance(payload, dict) and payload.get("format_version") == 1 and
            payload.get("kind") in CHECKPOINT_KINDS.values(), "unsupported checkpoint")
    return payload


@torch.no_grad()
def verify_reload(model, checkpoint, split, device, batch_size, chunk_size, steps, seed):
    loaded = load_checkpoint(checkpoint)
    family = next(name for name, kind in CHECKPOINT_KINDS.items()
                  if kind == loaded["kind"])
    restored = model_from_config(family, loaded["model_config"]).to(device)
    restored.load_state_dict(loaded["state_dict"], strict=True)
    restored.eval()
    require(all(torch.equal(value.cpu(), loaded["state_dict"][key])
                for key, value in model.state_dict().items()), "checkpoint state mismatch")
    batch = next(split.batches(min(batch_size, 2), device))
    results = []
    for candidate in (model.eval(), restored):
        gen = torch.Generator(device=device).manual_seed(seed)
        results.append(sample_model(candidate, batch, 4, gen, chunk_size, steps))
    require(torch.allclose(results[0]["y_samples"], results[1]["y_samples"], rtol=1e-6, atol=1e-7),
            "checkpoint sample reload parity failed")
    if isinstance(model, EnvironmentMixtureResidualFlow) and not isinstance(
            model, EnvironmentGaussianPriorFlow):
        for name in ("sample_weights","lower_95","upper_95","residual_uncertainty"):
            require(torch.allclose(results[0][name],results[1][name],rtol=1e-6,atol=1e-7),
                    "checkpoint weighted distribution reload mismatch: "+name)
    return {"state_equal": True, "seeded_sample_reload_equal": True,
            "max_sample_absolute_difference": float((results[0]["y_samples"] - results[1]["y_samples"]).abs().max())}


def train_mode(mode, initial_state, config, splits, provenance, args, device,
               output, mixture_statistics=None, prior_metadata=None,
               prior_metadata_file_sha256=None):
    best, trace = None, []
    for lr in args.lrs:
        seed_all(args.seed)
        model = model_from_config(args.family, dict(config, mode=mode)).to(device)
        model.load_state_dict({key: initial_state[key] for key in model.state_dict()},
                              strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        seed_all(args.seed + 100)
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = np.random.RandomState(args.seed + epoch).permutation(splits["train"].size)
            total, count = 0., 0
            for batch in splits["train"].batches(args.batch_size, device, order):
                optimizer.zero_grad(set_to_none=True)
                if args.family in ("environment_mixture", "environment_gaussian_prior"):
                    loss, _ = model.training_loss(
                        batch["condition"], batch["point"], batch["truth"],
                        torch.ones_like(batch["scale"]),
                        sample_level_q_torch(batch["q"]),
                        train_env_mass=mixture_statistics["train_environment_mass"],
                        train_size=mixture_statistics["train_size"])
                else:
                    loss, _ = model.training_loss(
                        batch["condition"], batch["point"], batch["truth"],
                        batch["scale"], **model_context(model, batch))
                require(bool(torch.isfinite(loss)), "nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                require(bool(torch.isfinite(norm)), "nonfinite gradient")
                optimizer.step()
                total += float(loss.detach()) * len(batch["point"])
                count += len(batch["point"])
            val_samples = (args.val_samples if args.family == "environment_gaussian_prior"
                           else args.samples)
            val = evaluate(model, splits["val"], device, args.batch_size, val_samples,
                           args.chunk_size, args.steps, args.seed + 601)
            trace.append(dict(lr=lr, epoch=epoch, train_loss=total / count, val_CRPS=val["CRPS"]))
            if best is None or val["CRPS"] < best["val"]["CRPS"]:
                best = dict(state_dict=cpu_state(model), lr=lr, epoch=epoch, val=val)
            print("%s lr=%g epoch=%d VAL_CRPS=%.6g" % (mode, lr, epoch, val["CRPS"]), flush=True)
    model.load_state_dict(best["state_dict"], strict=True)
    mode_dir = output / mode
    mode_dir.mkdir()
    model_config = (dict(model.config(), mode=mode)
                    if args.family in ("environment_mixture", "environment_gaussian_prior")
                    else model.config())
    payload = dict(format_version=1, kind=CHECKPOINT_KINDS[args.family],
                   model_config=model_config, state_dict=best["state_dict"],
                   selected_lr=best["lr"], selected_epoch=best["epoch"],
                   selection_metric="VAL CRPS", seed=args.seed,
                   source_fingerprint=provenance["source_fingerprint"],
                   prediction_units=prediction_units(provenance),
                   inference=dict(samples=args.samples, chunk_size=args.chunk_size, steps=args.steps),
                   smoke_test=args.smoke_test)
    if args.family != "environment_gaussian_prior":
        payload["interval_note"] = INTERVAL_NOTE
    if args.family == "environment_mixture":
        payload.update(train_statistics=mixture_statistics,
                       residual_scale="identity_in_prediction_units",
                       sampling_protocol=SOFT_MIXTURE_SAMPLING)
        payload["inference"].update(samples_per_environment=args.samples,
            total_weighted_trajectories=args.samples*model.environments)
    if args.family == "environment_gaussian_prior":
        require(prior_metadata is not None and
                prior_buffer_sha256(best["state_dict"]) ==
                prior_metadata["prior_buffer_sha256"],
                "selected checkpoint mutated the frozen TRAIN Gaussian prior")
        payload.update(prior_metadata=prior_metadata,
                       prior_metadata_digest=canonical_hash(prior_metadata),
                       prior_metadata_file_sha256=prior_metadata_file_sha256,
                       residual_scale="identity_in_prediction_units",
                       sampling_protocol=GAUSSIAN_PRIOR_SAMPLING)
        payload["inference"].update(val_samples=args.val_samples,
                                    test_samples=GAUSSIAN_PRIOR_TEST_DRAWS)
    checkpoint = mode_dir / "best.pt"
    with checkpoint.open("xb") as stream:
        torch.save(payload, stream)
    reload_check = verify_reload(model, checkpoint, splits["val"], device, args.batch_size,
                                 args.chunk_size, args.steps, args.seed + 800)
    # TEST is first evaluated only after epoch/LR selection is finished.
    test_samples = (GAUSSIAN_PRIOR_TEST_DRAWS if args.family == "environment_gaussian_prior"
                    else args.samples)
    test = evaluate(model, splits["test"], device, args.batch_size, test_samples,
                    args.chunk_size, args.steps, args.seed + 603,
                    uncertainty_path=mode_dir/"test_uncertainty.csv" if args.family=="environment_mixture" else None,
                    test=args.family == "environment_gaussian_prior",
                    sample_path=mode_dir/"test_samples.npy" if args.family == "environment_gaussian_prior" and args.save_samples else None)
    report = dict(family=args.family, mode=mode, selected_epoch=best["epoch"], selected_lr=best["lr"],
                  selection_metric="VAL CRPS", val=best["val"], test=test, trace=trace,
                  checkpoint_reload=reload_check, prediction_units=prediction_units(provenance),
                  scientific_result=not args.smoke_test)
    if args.family != "environment_gaussian_prior":
        report["interval_note"] = INTERVAL_NOTE
    if args.family == "environment_mixture":
        report.update(train_statistics=mixture_statistics,
                      residual_scale="identity_in_prediction_units",
                      sampling_protocol=SOFT_MIXTURE_SAMPLING,
                      test_variance_diagnostic=test["uncertainty"])
    if args.family == "environment_gaussian_prior":
        report.update(prior_metadata=prior_metadata,
                      prior_metadata_file_sha256=prior_metadata_file_sha256,
                      residual_scale="identity_in_prediction_units",
                      sampling_protocol=GAUSSIAN_PRIOR_SAMPLING)
    write_json(mode_dir / "metrics.json", report)
    return report


def prediction_units(provenance):
    return provenance.get("prediction_units", provenance.get("manifest", {}).get("prediction_units"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke-test", action="store_true", help="tiny synthetic CPU plumbing check")
    source.add_argument("--input-dir", type=Path, help="strictly validated frozen .npy exports")
    parser.add_argument("--require-full-test", action="store_true",
                        help="require TSLib-style full stride-one TEST coverage")
    parser.add_argument("--output-dir", type=Path, required=True, help="must not already exist")
    parser.add_argument("--checkpoint", type=Path, help="trusted best.pt: report only, never retrain")
    parser.add_argument("--family", choices=tuple(CHECKPOINT_KINDS), default="softenv")
    parser.add_argument("--modes", choices=tuple(sorted(set(
                            SOFTENV_MODES + COMPLEMENTARY_MODES + MIXTURE_MODES +
                            GAUSSIAN_PRIOR_MODES))),
                        nargs="+", help="defaults to all modes of the selected family")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lrs", type=float, nargs="+")
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--samples", type=int,
                        help="trajectory count; Gaussian-prior TEST requires exactly 100")
    parser.add_argument("--val-samples", type=int,
                        help="Gaussian-prior VAL trajectory count (may be below 100)")
    parser.add_argument("--save-samples", action="store_true",
                        help="Gaussian-prior only: save final TEST [N,100,H,C] samples")
    parser.add_argument("--prior-variance-floor", type=float, default=1e-6,
                        help="Gaussian-prior TRAIN variance floor in prediction units squared")
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--support-prior", type=float, default=5.)
    parser.add_argument("--modulation-lambda", type=float, default=.75,
                        help="one fixed complementary modulation strength; no lambda search")
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--mixture-diagnostic-rows", type=int, default=8,
                        help="deprecated, retained for old commands; diagnostics now cover all TEST rows")
    parser.add_argument("--mixture-diagnostic-samples", type=int,
                        help="deprecated; diagnostics reuse all conditional prediction draws")
    args = parser.parse_args(argv)
    args.epochs = args.epochs if args.epochs is not None else (2 if args.smoke_test else 5)
    args.lrs = args.lrs if args.lrs is not None else ([1e-3] if args.smoke_test else [1e-4])
    args.batch_size = args.batch_size if args.batch_size is not None else (8 if args.smoke_test else 32)
    family_modes = (SOFTENV_MODES if args.family == "softenv" else
                    MIXTURE_MODES if args.family == "environment_mixture" else
                    GAUSSIAN_PRIOR_MODES if args.family == "environment_gaussian_prior" else
                    COMPLEMENTARY_MODES)
    args.modes = args.modes if args.modes is not None else list(family_modes)
    args.mixture_diagnostic_samples = (
        args.mixture_diagnostic_samples if args.mixture_diagnostic_samples is not None
        else (4 if args.smoke_test else 16))
    require(set(args.modes).issubset(family_modes),
            "selected modes do not belong to the requested family")
    require(len(set(args.modes)) == len(args.modes), "duplicate modes are not permitted")
    require(len(set(args.lrs)) == len(args.lrs), "duplicate learning rates are not permitted")
    require(0 <= args.seed < 2**32 - max(args.epochs, 1000), "seed outside supported range")
    require(all(math.isfinite(lr) and lr > 0 for lr in args.lrs), "learning rates must be positive")
    require(math.isfinite(args.grad_clip) and args.grad_clip > 0, "grad-clip must be positive")
    require(math.isfinite(args.support_prior) and args.support_prior > 0, "support-prior must be positive")
    require(math.isfinite(args.modulation_lambda) and 0 <= args.modulation_lambda < 1,
            "modulation-lambda must be in [0,1)")
    require(min(args.epochs, args.batch_size, args.chunk_size, args.threads) > 0,
            "epochs, batch-size, chunk-size and threads must be positive")
    require(math.isfinite(args.prior_variance_floor) and args.prior_variance_floor > 0,
            "prior-variance-floor must be positive and finite")
    require(args.family == "environment_gaussian_prior" or
            (args.val_samples is None and not args.save_samples),
            "val-samples and save-samples are only for environment_gaussian_prior")
    require(args.val_samples is None or args.val_samples >= 2,
            "val-samples must be at least two")
    require(args.mixture_diagnostic_rows > 0 and args.mixture_diagnostic_samples >= 2,
            "mixture diagnostic requires positive rows and at least two draws")
    require(not args.output_dir.exists(), "output-dir already exists; choose a new directory")
    if args.smoke_test:
        require(args.device == "cpu", "--smoke-test is explicitly a CPU plumbing check")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    require(device.type in ("cpu", "cuda"), "device must be cpu or cuda[:index]")
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    checkpoint = load_checkpoint(args.checkpoint) if args.checkpoint else None
    if checkpoint:
        require(checkpoint["kind"] == CHECKPOINT_KINDS[args.family],
                "checkpoint family mismatch; pass its original --family")
        require(checkpoint["seed"] == args.seed, "checkpoint seed mismatch; pass its original --seed")
        require(checkpoint["smoke_test"] == args.smoke_test, "cannot mix smoke and scientific exports")
    defaults = checkpoint["inference"] if checkpoint else {}
    default_samples = (GAUSSIAN_PRIOR_TEST_DRAWS if args.family == "environment_gaussian_prior"
                       else (16 if args.smoke_test else 100))
    args.samples = args.samples if args.samples is not None else defaults.get("samples", default_samples)
    if args.family == "environment_gaussian_prior":
        args.val_samples = (args.val_samples if args.val_samples is not None else
                            defaults.get("val_samples", 4 if args.smoke_test else 16))
        require(args.samples == GAUSSIAN_PRIOR_TEST_DRAWS and args.val_samples >= 2,
                "Gaussian-prior TEST requires exactly 100 total draws; VAL requires >=2")
    args.steps = args.steps if args.steps is not None else defaults.get("steps", 3 if args.smoke_test else 12)
    require(args.samples >= 2 and args.steps > 0, "samples >= 2 and steps > 0 required")
    if args.smoke_test:
        print("SYNTHETIC CPU SMOKE TEST ONLY: no scientific or coverage claims.", flush=True)
        splits, dimensions, provenance = synthetic_exports(args.seed, args.family)
    else:
        print("Validating frozen exports, all upstream artifacts, cutoffs and purge boundaries...", flush=True)
        splits, dimensions, provenance = load_exports(
            args.input_dir, args.require_full_test, family=args.family)
    config = {key: dimensions[key] for key in ("dim", "pred_len", "patch_len", "environments")}
    if args.family == "softenv":
        config["support_prior"] = args.support_prior
    elif args.family == "complementary":
        config.update(modulation_lambda=args.modulation_lambda, eps_rel=1e-6,
                      allow_no_identity=False)
    else:
        config["channels"] = dimensions["channels"]
        if args.family == "environment_gaussian_prior":
            config["prediction_units"] = prediction_units(provenance)
    mixture_statistics = (mixture_train_statistics(splits["train"])
                          if args.family == "environment_mixture" else None)
    prior_metadata = None
    gaussian_initial_state = None
    if args.family == "environment_gaussian_prior":
        if checkpoint:
            prior_metadata = verify_gaussian_prior_checkpoint(
                checkpoint, provenance, args.prior_variance_floor)
            original_metadata_file = args.checkpoint.parent.parent / "prior_metadata.json"
            if original_metadata_file.is_file():
                require(sha256_file(original_metadata_file) ==
                        checkpoint.get("prior_metadata_file_sha256") and
                        read_json(original_metadata_file) == prior_metadata,
                        "saved Gaussian-prior metadata file differs from checkpoint")
        else:
            seed_all(args.seed)
            prior_model = model_from_config(
                args.family, dict(config, mode="gaussian_prior"))
            prior_metadata = fit_gaussian_prior_once(
                prior_model, splits["train"], provenance,
                args.prior_variance_floor)
            gaussian_initial_state = cpu_state(prior_model)
        mass = np.asarray(prior_metadata["train_environment_mass"], dtype=np.float64)
        mixture_statistics = {
            "train_size": int(prior_metadata["train_size"]),
            "train_environment_mass": mass.tolist(),
            "train_environment_prevalence": (mass / mass.sum()).tolist(),
        }
    if checkpoint:
        require(checkpoint["source_fingerprint"] == provenance["source_fingerprint"],
                "checkpoint and input provenance differ")
        require(all(checkpoint["model_config"][key] == value for key, value in config.items()),
                "checkpoint architecture and input configuration differ")
        if args.family == "environment_mixture":
            recorded_statistics=checkpoint.get("train_statistics") or {}
            def same_stat(name):
                old=np.asarray(recorded_statistics.get(name,[]),dtype=np.float64)
                new=np.asarray(mixture_statistics[name],dtype=np.float64)
                return old.shape==new.shape and np.allclose(old,new,rtol=1e-6,atol=1e-8)
            require(recorded_statistics.get("train_size")==mixture_statistics["train_size"] and
                    all(same_stat(key) for key in ("train_environment_mass","train_environment_prevalence")) and
                    checkpoint.get("residual_scale") == "identity_in_prediction_units",
                    "checkpoint full-TRAIN mass or residual units differ")
    active_modes = [checkpoint["model_config"]["mode"]] if checkpoint else args.modes
    modulation_audit, donor_arrays = (
        prepare_modulation(splits, config, active_modes, args.batch_size,
                           device, args.seed, args.smoke_test)
        if args.family == "complementary" else (None, {}))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    prior_metadata_file_sha256 = None
    if prior_metadata is not None:
        prior_metadata_path = args.output_dir / "prior_metadata.json"
        write_json(prior_metadata_path, prior_metadata)
        prior_metadata_file_sha256 = sha256_file(prior_metadata_path)
    residual_bank = (write_mixture_residual_bank(
        splits["train"], args.output_dir, provenance, mixture_statistics)
        if args.family == "environment_mixture" and not args.smoke_test else None)
    for split_name, donors in donor_arrays.items():
        donor_path = args.output_dir / modulation_audit[split_name]["donor_indices_file"]
        with donor_path.open("xb") as stream:
            np.save(stream, donors, allow_pickle=False)
        modulation_audit[split_name]["donor_file_sha256"] = sha256_file(donor_path)
    run_config = dict(vars(args))
    for key, value in list(run_config.items()):
        if isinstance(value, Path):
            run_config[key] = str(value.resolve())
    run_config.update(dimensions=dimensions, provenance=provenance,
                      modulation_audit=modulation_audit,
                      selection="VAL CRPS selects epoch and learning rate separately within each mode; TEST report only",
                      protocol="identical initialization, data order, RNG seed, epoch budget and LR grid in all modes",
                      interval_note=INTERVAL_NOTE,
                      metric_space="decoded prediction units; never divided by per-window scale",
                      versions={"python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": np.__version__})
    if args.family == "environment_mixture":
        run_config.update(train_statistics=mixture_statistics,
                          residual_scale="identity_in_prediction_units",
                          residual_definition="truth_minus_frozen_point",
                          residual_bank=residual_bank,
                          q_normalization="row_normalized_after_strict_categorical_validation",
                          q_semantics="every_environment_M_full_trajectories_each_weight_q_e_over_M",
                          sampling_protocol=SOFT_MIXTURE_SAMPLING,
                          samples_per_environment=args.samples,
                          total_weighted_trajectories=args.samples*dimensions["environments"])
    if args.family == "environment_gaussian_prior":
        run_config.update(train_statistics=mixture_statistics,
                          prior_metadata=prior_metadata,
                          prior_metadata_file_sha256=prior_metadata_file_sha256,
                          residual_scale="identity_in_prediction_units",
                          residual_definition="truth_minus_frozen_point",
                          sampling_protocol=GAUSSIAN_PRIOR_SAMPLING,
                          val_samples=args.val_samples,
                          test_samples=GAUSSIAN_PRIOR_TEST_DRAWS,
                          score_protocol="point_MSE_MAE_and_equal_draw_empirical_CRPS_only")
        run_config.pop("interval_note", None)
    write_json(args.output_dir / "config.json", run_config)
    if checkpoint:
        model = model_from_config(args.family, checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        val_samples = (args.val_samples if args.family == "environment_gaussian_prior"
                       else args.samples)
        report = dict(family=args.family, mode=checkpoint["model_config"]["mode"], report_only=True,
                      prediction_units=prediction_units(provenance), scientific_result=not args.smoke_test,
                      val=evaluate(model, splits["val"], device, args.batch_size, val_samples,
                                   args.chunk_size, args.steps, args.seed + 601),
                      test=evaluate(model, splits["test"], device, args.batch_size, args.samples,
                                    args.chunk_size, args.steps, args.seed + 603,
                                    uncertainty_path=args.output_dir/"test_uncertainty.csv" if args.family=="environment_mixture" else None,
                                    test=args.family == "environment_gaussian_prior",
                                    sample_path=args.output_dir/"test_samples.npy" if args.family == "environment_gaussian_prior" and args.save_samples else None))
        if args.family != "environment_gaussian_prior":
            report["interval_note"] = INTERVAL_NOTE
        if args.family == "environment_mixture":
            report.update(train_statistics=mixture_statistics,
                          residual_scale="identity_in_prediction_units",
                          sampling_protocol=SOFT_MIXTURE_SAMPLING,
                          checkpoint_selection_sampling_protocol=checkpoint.get("sampling_protocol","legacy_categorical"),
                          test_variance_diagnostic=report["test"]["uncertainty"])
        if args.family == "environment_gaussian_prior":
            report.update(prior_metadata=prior_metadata,
                          prior_metadata_file_sha256=prior_metadata_file_sha256,
                          sampling_protocol=GAUSSIAN_PRIOR_SAMPLING,
                          residual_scale="identity_in_prediction_units")
        write_json(args.output_dir / "metrics.json", report)
    else:
        seed_all(args.seed)
        initial_mode = ("baseline" if args.family == "softenv" else
                        "mixture" if args.family == "environment_mixture" else
                        "gaussian_prior" if args.family == "environment_gaussian_prior" else
                        "complementary_u")
        initial_state = (gaussian_initial_state if gaussian_initial_state is not None else
                         cpu_state(model_from_config(args.family,
                                                     dict(config, mode=initial_mode))))
        reports = {mode: train_mode(mode, initial_state, config, splits, provenance,
                                    args, device, args.output_dir,
                                    mixture_statistics, prior_metadata,
                                    prior_metadata_file_sha256) for mode in args.modes}
        write_json(args.output_dir / "summary.json", reports)
    if modulation_audit is not None:
        write_json(args.output_dir / "clarity_diagnostic.json",
                   retrospective_clarity_audit(splits, config, args.batch_size, device))
    print("Complete: " + str(args.output_dir.resolve()), flush=True)
    if args.family != "environment_gaussian_prior":
        print(INTERVAL_NOTE, flush=True)


if __name__ == "__main__":
    main()
