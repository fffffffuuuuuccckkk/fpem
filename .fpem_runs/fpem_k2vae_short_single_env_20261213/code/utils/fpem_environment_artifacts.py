"""Immutable, TRAIN-only original EIIL teacher/router registry.

The environment is shared across downstream run IDs for the exact A0, data,
TRAIN sample IDs and discovery/router configuration. An existing incomplete,
inconsistent or damaged artifact raises; it is never silently replaced or
reused. Changing the configuration naturally selects a different directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping

import numpy as np
import torch

from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry, _digest, _file_lock, _validate_sha
from models.predictive_env.original_eiil import (
    ORIGINAL_EIIL_PROTOCOL, ORIGINAL_EIIL_GRADIENT_TYPE, ORIGINAL_EIIL_ENV_NUM,
)
from models.predictive_env.identity_tensor_eiil import load_history_router


SCHEMA = "fpem_train_environment_artifact_v1"
Q_FILENAME = "assignments_train.npz"
ROUTER_FILENAME = "router.pt"
META_FILENAME = "environment_meta.json"


def _native(value):
    """Canonical JSON-compatible provenance; do not serialize opaque objects."""
    if isinstance(value, np.generic):
        return _native(value.item())
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("environment signature keys must be strings")
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(x) for x in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"non-JSON environment provenance: {type(value).__name__}")


def _canonical(value) -> bytes:
    return json.dumps(_native(value), sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _positive_int(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ValueError(f"invalid environment {name}: {value!r}")


def _finite_number(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
        raise ValueError(f"invalid environment {name}: {value!r}")


def _coerce_ids(sample_ids) -> np.ndarray:
    ids = np.asarray(sample_ids)
    if ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu":
        raise ValueError("environment sample IDs must be one-dimensional TRAIN integer starts")
    if ids.dtype.kind == "u" and np.any(ids > np.iinfo(np.int64).max):
        raise ValueError("TRAIN sample ID exceeds int64")
    ids = np.ascontiguousarray(ids, dtype="<i8")
    if np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("TRAIN sample IDs must be nonnegative, unique and ordered")
    return ids


def _signature(key: ArtifactKey, signature: Mapping[str, Any], ids: np.ndarray) -> dict:
    config = _native(signature)
    required = {"a0_sha256", "data_sha256", "dataset", "seq_len", "pred_len", "channels",
                "env_num", "algorithm", "steps", "lr", "balance_weight", "seed", "router"}
    if not isinstance(config, dict):
        raise ValueError("environment signature must be a mapping")
    if required - config.keys():
        raise ValueError(f"incomplete environment signature: {sorted(required - set(config))}")
    if config["dataset"] != key.dataset or config["pred_len"] != key.horizon:
        raise ValueError("environment signature dataset/horizon differs from registry key")
    if config["algorithm"] != ORIGINAL_EIIL_PROTOCOL:
        raise ValueError("new environment artifacts require original scalar-probe EIIL; old Tensor EIIL is not reusable")
    config["gradient_type"] = config.get("gradient_type", ORIGINAL_EIIL_GRADIENT_TYPE)
    if config["gradient_type"] != ORIGINAL_EIIL_GRADIENT_TYPE:
        raise ValueError("environment signature must describe original scalar-probe autograd")
    for name,value in {"probe":"scalar_one", "assignment_parameterization":"single_logit_sigmoid_complement",
                       "gradient_normalization":"all_train_windows", "optimizer":"Adam_autograd",
                       "dtype":"float32", "entropy_weight":0.}.items():
        if config.setdefault(name,value)!=value:
            raise ValueError(f"environment signature changes original EIIL: {name}")
    config["source_split"] = config.get("source_split", "train")
    if config["source_split"] != "train":
        raise ValueError("environment artifacts may be computed from TRAIN only")
    config["a0_sha256"] = _validate_sha(config["a0_sha256"], "A0 SHA256")
    config["data_sha256"] = _validate_sha(config["data_sha256"], "data SHA256")
    for name in ("seq_len", "pred_len", "channels", "env_num", "steps"):
        _positive_int(config[name], name)
    if config["env_num"] != ORIGINAL_EIIL_ENV_NUM:
        raise ValueError("original EIIL requires exactly two environments")
    _positive_int(config["seed"], "seed", allow_zero=True)
    _finite_number(config["lr"], "lr")
    _finite_number(config["balance_weight"], "balance_weight", allow_zero=True)
    if config["balance_weight"]!=0.:
        raise ValueError("original EIIL must not add a balance penalty")
    router = config["router"]
    router_required = {"epochs", "lr", "batch_size", "hidden_dim", "seed"}
    if not isinstance(router, dict) or router_required - router.keys():
        raise ValueError("incomplete history router signature")
    for name in ("epochs", "batch_size", "hidden_dim"):
        _positive_int(router[name], f"router.{name}")
    _positive_int(router["seed"], "router.seed", allow_zero=True)
    _finite_number(router["lr"], "router.lr")
    router["key_dim"] = router.get("key_dim", 64)
    _positive_int(router["key_dim"], "router.key_dim")
    # Bind even when caller did not repeat the canonical registry-key fields.
    identity = {"dataset": key.dataset, "pred_len": key.horizon, "backbone": key.backbone,
                "exog": key.exog, "registry_seed": key.seed}
    for name, expected in identity.items():
        if name in config and config[name] != expected:
            raise ValueError(f"environment signature {name} differs from registry key")
    return {"schema": SCHEMA, "key": identity, "signature": config,
            "sample_count": len(ids), "sample_id_sha256": _sha(ids.tobytes())}


def _validate_q(q, ids, environments):
    if isinstance(q, torch.Tensor):
        q = q.detach().cpu().numpy()
    q = np.ascontiguousarray(q, dtype=np.float32)
    if (q.shape != (len(ids), environments) or not np.isfinite(q).all()
            or np.any(q < 0) or not np.allclose(q.sum(1), 1., atol=1e-5, rtol=0)):
        raise ValueError("saved environment assignments must be finite normalized soft q[N,K]")
    if np.any(q.astype(np.float64).sum(0) <= 0):
        raise ValueError("saved environment assignments have an empty environment")
    return q


def _validate_router(payload, signature):
    expected = {"key_dim": signature["router"]["key_dim"],
                "hidden_dim": signature["router"]["hidden_dim"],
                "env_num": signature["env_num"]}
    if not isinstance(payload, dict) or payload.get("config") != expected:
        raise ValueError("router checkpoint configuration differs from environment signature")
    if payload.get("protocol") != "sample_history_router_v1":
        raise ValueError("unsupported history router checkpoint protocol")
    state = payload.get("state_dict")
    if (not isinstance(state, dict) or not state or not all(
            isinstance(v, torch.Tensor) and v.device.type == "cpu" and torch.isfinite(v).all()
            for v in state.values())):
        raise ValueError("router state must contain finite CPU parameters")
    # A real strict state-dict reconstruction catches malformed parameter sizes.
    # fork_rng prevents validation of a reused artifact from altering training RNG.
    with torch.random.fork_rng(devices=[]):
        load_history_router(payload)
    info = payload.get("fit_info")
    if info is not None:
        if not isinstance(info, dict):
            raise ValueError("router fit_info must be a mapping")
        for name in ("epochs", "lr", "batch_size", "seed", "weight_decay", "max_batch_elements"):
            if name in signature["router"] and name in info and signature["router"][name] != info[name]:
                raise ValueError(f"saved router fit_info differs from signature: {name}")


def _read(folder, identity, ids, *, reused):
    config_sha = _sha(_canonical(identity))
    meta_path = folder / META_FILENAME
    if not meta_path.is_file():
        raise ValueError(f"incomplete environment artifact (missing metadata): {folder}")
    with meta_path.open(encoding="utf-8") as f:
        metadata = json.load(f)
    if (_canonical(metadata.get("identity")) != _canonical(identity) or
            metadata.get("config_sha256") != config_sha):
        raise ValueError(f"environment artifact configuration mismatch: {folder}")
    fit_metadata=metadata.get("fit_metadata",{})
    teacher_info=fit_metadata.get("teacher",{})
    if teacher_info and teacher_info.get("protocol")!=ORIGINAL_EIIL_PROTOCOL:
        raise ValueError("environment teacher provenance does not match original EIIL")
    files = metadata.get("file_sha256", {})
    for name in (Q_FILENAME, ROUTER_FILENAME):
        path = folder / name
        if not path.is_file() or files.get(name) != _digest(path):
            raise ValueError(f"environment artifact checksum mismatch: {path}")
    with np.load(folder / Q_FILENAME, allow_pickle=False) as stored:
        if set(stored.files) != {"sample_id", "q"}:
            raise ValueError("environment payload must only contain TRAIN sample IDs and q")
        if not np.array_equal(_coerce_ids(stored["sample_id"]), ids):
            raise ValueError("environment TRAIN sample IDs do not match the requested windows")
        if stored["q"].dtype != np.float32:
            raise ValueError("unexpected q storage dtype")
        q = _validate_q(stored["q"], ids, identity["signature"]["env_num"])
    # These are local, checksum-validated, immutable checkpoints created by this utility.
    # weights_only is unavailable in older PyTorch versions supported by the repo.
    payload = torch.load(folder / ROUTER_FILENAME, map_location="cpu")
    _validate_router(payload, identity["signature"])
    return q, payload, {"artifact_dir": str(folder), "reused": bool(reused),
                        "q_sha256": files[Q_FILENAME], "router_sha256": files[ROUTER_FILENAME],
                        "config_sha256": config_sha, "sample_id_sha256": identity["sample_id_sha256"],
                        "fit_metadata": metadata.get("fit_metadata", {})}


def get_or_fit_environment(registry_root, key: ArtifactKey, signature: Mapping[str, Any],
                           sample_ids, fit_callback: Callable[[], tuple]):
    """Return `(q, router_checkpoint, provenance)` using a single exact TRAIN fit.

    `fit_callback()` must return `(TRAIN q, CPU router_checkpoint, diagnostic metadata)`.
    Metadata/config contain diagnostics and fingerprints, not raw X, Y or gradients.
    An exact existing artifact bypasses the callback entirely. The signature hash
    includes ordered sample IDs, so changing TRAIN ranges or stride cannot reuse q.
    """
    ids = _coerce_ids(sample_ids)
    identity = _signature(key, signature, ids)
    config_sha = _sha(_canonical(identity))
    parent = ArtifactRegistry(registry_root)._key_dir(key, "environments")
    folder = parent / config_sha
    parent.mkdir(parents=True, exist_ok=True)
    # Lock the exact environment identity while discovering and publishing it.
    # Other downstream runs wait for the same immutable teacher/router pair.
    with _file_lock(parent / ("." + config_sha + ".lock")):
        if folder.exists():
            return _read(folder, identity, ids, reused=True)
        q, payload, fit_metadata = fit_callback()
        q = _validate_q(q, ids, identity["signature"]["env_num"])
        _validate_router(payload, identity["signature"])
        fit_metadata = _native(fit_metadata)
        with tempfile.TemporaryDirectory(prefix=".environment_stage_", dir=parent) as staging:
            stage = Path(staging) / "artifact"
            stage.mkdir()
            np.savez_compressed(stage / Q_FILENAME, sample_id=ids, q=q)
            torch.save(payload, stage / ROUTER_FILENAME)
            metadata = {"identity":identity, "config_sha256":config_sha,
                        "file_sha256":{name:_digest(stage / name) for name in (Q_FILENAME,ROUTER_FILENAME)},
                        "fit_metadata":fit_metadata}
            (stage / META_FILENAME).write_text(json.dumps(metadata, ensure_ascii=False,
                    indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            result = _read(stage, identity, ids, reused=False)
            # Same-filesystem directory rename makes the complete artifact visible at once.
            # No existing artifact is overwritten (all publishers share the lock).
            os.rename(stage, folder)
        result[2]["artifact_dir"] = str(folder)
        return result


def get_or_fit_teacher(registry_root, key, signature, sample_ids, fit_callback):
    """Reuse the same EIIL assignments without loading or fitting a Router."""
    ids = _coerce_ids(sample_ids)
    identity = _signature(key, signature, ids)
    digest = _sha(_canonical(identity))
    parent = ArtifactRegistry(registry_root)._key_dir(key, "environments")
    existing, teacher_only = parent / digest, parent / (digest + "_teacher")
    parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(parent / ("." + digest + ".lock")):
        folder = existing if existing.is_dir() else teacher_only
        reused = folder.is_dir()
        if not reused:
            q, info = fit_callback()
            q = _validate_q(q, ids, identity["signature"]["env_num"])
            with tempfile.TemporaryDirectory(dir=parent) as temporary:
                stage = Path(temporary) / "teacher"
                stage.mkdir()
                np.savez_compressed(stage/Q_FILENAME,sample_id=ids,q=q)
                meta = {"identity":identity,"config_sha256":digest,
                        "file_sha256":{Q_FILENAME:_digest(stage/Q_FILENAME)},
                        "fit_metadata":{"teacher":_native(info)}}
                (stage/META_FILENAME).write_text(json.dumps(meta,allow_nan=False),encoding="utf-8")
                os.rename(stage,folder)
        meta = json.loads((folder/META_FILENAME).read_text(encoding="utf-8"))
        checksum = _digest(folder/Q_FILENAME)
        if (meta["config_sha256"] != digest or _canonical(meta["identity"]) != _canonical(identity)
                or meta["file_sha256"][Q_FILENAME] != checksum
                or meta["fit_metadata"]["teacher"]["protocol"] != ORIGINAL_EIIL_PROTOCOL):
            raise ValueError("EIIL teacher provenance or checksum mismatch")
        with np.load(folder/Q_FILENAME,allow_pickle=False) as result:
            if not np.array_equal(result["sample_id"],ids):
                raise ValueError("EIIL teacher sample IDs differ")
            q = _validate_q(result["q"],ids,identity["signature"]["env_num"])
        return q, None, {"artifact_dir":str(folder),"q_sha256":checksum,"config_sha256":digest,
                         "fit_metadata":meta["fit_metadata"],"router_sha256":None,"reused":reused}
