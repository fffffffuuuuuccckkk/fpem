"""Offline TEST EIIL with archived TRAIN assignments fixed in the joint objective."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize

from models.predictive_env.identity_tensor_eiil import load_history_router
from models.predictive_env.original_eiil import ORIGINAL_EIIL_PROTOCOL, fit_fixed_reference_assignments
from models.predictive_env.paired_memory.memory_bank import history_key
from models.predictive_env.periodic_exog import _split_bounds
from models.predictive_env.soft_environment_subspace import SoftEnvironmentSubspace
from tools.fpem_streamed_invariance import _ordered_loader
from tools.fpem_tslib_data import datasets_and_loaders, load_a0, read_json
from tools.run_fpem import write_json
from tools.run_fpem_test_environment_comparison import (
    calendar_summary, fit_additional_models, gradient_order, knn_probabilities, offline_eiil,
    summarize, support_summary, write_csv,
)
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry, _digest
from utils.fpem_environment_artifacts import _read


METHODS = ("router", "pca_fisher", "cosine_knn", "M2_calendar_fisher", "M4_support", "M5_pca", "Fusion")
CONTROLS = ("pca_fisher_history_only", "M3_same_fit", "train_majority")


def anchored_test_eiil(train_q, train_grad, test_grad, *, steps, lr, seed):
    """Optimize TEST logits against the same full-sample EIIL risk, with TRAIN Q frozen.

    The fixed probe is scalar w=1. Its per-window derivative g was computed from
    frozen A0 predictions and the matching outcome. The exact joint probe
    gradients are computed as sufficient statistics before autograd updates q.
    """
    train_sum = train_q.astype(np.float64).T @ train_grad
    return fit_fixed_reference_assignments(test_grad, train_sum, len(train_q), steps=steps, lr=lr, seed=seed)


@torch.no_grad()
def frozen_arrays(model, dataset, ids, args, router=None):
    """Stream TSLib A0 once to obtain scalar gradients and history-only features."""
    keys, hidden_rows, calendars, gradients, routes = [], [], [], [], []
    for history, future, marks, _ in _ordered_loader(dataset, ids, args):
        history, marks = history.float(), marks.float()
        latent, shift, scale = model.core.encode(history, exog=marks if model.exog_enabled else None)
        forecast = model.core.forecast_head(latent).transpose(1, 2) * scale + shift
        targets = future[:, -args.pred_len:].float()
        if forecast.shape != targets.shape or forecast.shape[1:] != (args.pred_len, args.enc_in):
            raise ValueError("A0 and TSLib target dimensions differ")
        if model.exog_enabled:
            latent, _, _ = model.core.encode(history)
        hidden_rows.append(torch.cat((latent.mean((1, 2)), latent.std((1, 2), unbiased=False)), dim=-1))
        gradients.append((forecast * (forecast - targets)).mean((1, 2)).mul(2.).cpu())
        key = history_key(history, 64)
        keys.append(normalize(key.flatten(1), dim=1))
        calendars.append(calendar_summary(marks))
        if router is not None:
            routes.append(router(key).softmax(-1).numpy())
    return (torch.cat(keys), {"endogenous": torch.cat(hidden_rows), "exogenous": torch.cat(calendars)},
            torch.cat(gradients).numpy(), np.concatenate(routes) if routes else None)


def check_train_probe(q_train, train_grad, meta):
    if train_grad.shape != (len(q_train),) or not np.isfinite(train_grad).all():
        raise ValueError("TRAIN probe gradient windows differ from the frozen assignments")
    archived = meta["fit_metadata"]["teacher"]["environment_gradients"]
    np.testing.assert_allclose(q_train.astype(np.float64).T @ train_grad / len(q_train), archived,
                               rtol=5e-5, atol=2e-6)


def load_weather_comparators(opts, train_ids, provenance, a0_sha, data_sha):
    prior = read_json(opts.previous / "metrics.json")
    if (prior["a0_sha256"] != a0_sha or prior["csv_sha256"] != data_sha
            or prior["teacher_sha256"] != provenance["q_sha256"]
            or prior["router_sha256"] != provenance["router_sha256"]
            or prior["block_length"] != opts.block_length or prior["knn"] != opts.knn):
        raise ValueError("reuse requires the exact previous Weather predictors and TEST windows")
    probe = Path(prior["probe"])
    source = read_json(probe / "protocol.json")
    if (source["a0_sha256"], source["csv_sha256"]) != (a0_sha, data_sha) or _digest(Path(source["csv"])) != data_sha:
        raise ValueError("Weather gradient cache did not match the frozen A0/dataset")
    with np.load(probe / "windows_train.npz", allow_pickle=False) as rows:
        np.testing.assert_array_equal(rows["sample_id"], train_ids)
        train_grad = rows["gradient_scalar"]
    with np.load(opts.previous / "routes_test.npz", allow_pickle=False) as rows:
        test_ids, origin = rows["sample_id"], rows["origin"]
        test_grad, independent = rows["scalar_probe_gradient"], rows["reference"]
        predictions = {method: rows[method] for method in (*METHODS, *CONTROLS)}
        mass = rows["M4_support_mass"]
    test = source["splits"]["test"]
    np.testing.assert_array_equal(test_ids, np.arange(test["tslib_windows"]))
    np.testing.assert_array_equal(origin, test["window_first_index"] + test_ids + source["seq_len"])
    if source["splits"]["train"]["window_last_index"] >= test["window_first_index"]:
        raise ValueError("Weather TRAIN and TEST windows overlap")
    return train_grad, test_grad, test_ids, origin, predictions, independent, mass, {
        "previous_evaluation": str(opts.previous), "cached_test_reference_sha256": _digest(opts.previous / "routes_test.npz"),
        "M4_fit_rows": prior["M4_fit_rows"], "M4_calibration_rows": prior["M4_calibration_rows"],
        "expected_train_order": prior["train_order"],
    }


def predict_fresh(opts, key, ref, signature, q_train, router_state, train_ids, meta):
    cli = SimpleNamespace(data_path=None, root_path=None, dataset_root=opts.dataset_root,
                          gpu=-1, extract_batch_size=64, a0_config=None, num_workers=0,
                          inverse=False, a0_epochs=None, a0_lr=None, patience=3, lradj="type1", periodic_mode="both")
    model, args = load_a0(ref.checkpoint, ref.provenance, key, cli, "cpu")
    train, train_data, _ = datasets_and_loaders(args, "train")
    test, test_data, _ = datasets_and_loaders(args, "test")
    path = Path(args.root_path) / args.data_path
    if _digest(path) != signature["data_sha256"] or not train.scale or not test.scale or len(train) != len(train_ids):
        raise ValueError("current TSLib data differs from the original TRAIN environment artifact")
    for field in ("mean", "scale"):
        np.testing.assert_allclose(getattr(train.scaler, field + "_"), signature["normalization"][field],
                                   rtol=1e-10, atol=1e-12)
    count = len(pd.read_csv(path, usecols=["date"]))
    start, stop = _split_bounds(key.dataset, "test", count, args.seq_len)
    _, train_stop = _split_bounds(key.dataset, "train", count, args.seq_len)
    if start < train_stop or len(test) != stop - start - args.seq_len - args.pred_len + 1:
        raise ValueError("expected full TSLib TEST with no history overlap with TRAIN")
    test_ids = np.arange(len(test), dtype=np.int64)
    print(f"Scoring frozen A0 over {len(train)} TRAIN and {len(test)} TEST windows", flush=True)
    keys, features, train_grad, _ = frozen_arrays(model, train_data, train_ids, args)
    check_train_probe(q_train, train_grad, meta)
    order, _ = gradient_order(q_train, train_grad)
    q = q_train[:, order]
    query, test_features, test_grad, router_q = frozen_arrays(
        model, test_data, test_ids, args, load_history_router(router_state))
    router_q = router_q[:, order]
    cosine_q, _ = knn_probabilities(keys, query, q, opts.knn)
    fisher = SoftEnvironmentSubspace.fit(features, q)
    history_only = SoftEnvironmentSubspace.fit({"endogenous": features["endogenous"]}, q)
    predictions = {
        "router": router_q, "cosine_knn": cosine_q,
        "pca_fisher": fisher.match(test_features)["relative"].numpy(),
        "pca_fisher_history_only": history_only.match({"endogenous": test_features["endogenous"]})["relative"].numpy(),
        "train_majority": np.broadcast_to(np.eye(2)[np.bincount(q.argmax(1), minlength=2).argmax()], (len(test), 2)),
    }
    extras, mass, report = fit_additional_models(train_ids, args.seq_len + args.pred_len,
                                                features, test_features, q, router_q)
    predictions.update(extras)
    print("All history-only predictions prepared; optimizing diagnostic references", flush=True)
    independent = offline_eiil(test_grad, steps=signature["steps"], lr=signature["lr"], seed=signature["seed"])
    independent_order, _ = gradient_order(independent, test_grad)
    return train_grad, test_grad, test_ids, start + test_ids + args.seq_len, predictions, independent[:, independent_order], mass, report


def run(opts):
    torch.set_num_threads(opts.threads)
    registry = ArtifactRegistry(opts.registry)
    key = ArtifactKey(opts.backbone, opts.dataset, opts.horizon, opts.exog, opts.seed)
    meta = read_json(opts.environment / "environment_meta.json")
    signature = meta["identity"]["signature"]
    scope = signature["train_scope"]
    if (opts.environment.resolve().parent != registry._key_dir(key, "environments").resolve()
            or signature["algorithm"] != ORIGINAL_EIIL_PROTOCOL or signature["env_num"] != 2
            or scope["type"] != "full_TRAIN" or scope["stride"] != 1):
        raise ValueError("expected the exact original-EIIL full-TRAIN artifact")
    ref = registry.resolve_a0(key, run_id=opts.a0_run, sha256=signature["a0_sha256"])
    train_ids = np.arange(scope["total_windows"], dtype=np.int64)
    q_train, router_state, provenance = _read(opts.environment, meta["identity"], train_ids, reused=True)
    if opts.previous:
        arrays = load_weather_comparators(opts, train_ids, provenance, ref.sha256, signature["data_sha256"])
    else:
        arrays = predict_fresh(opts, key, ref, signature, q_train, router_state, train_ids, meta)
    train_grad, test_grad, test_ids, origin, predictions, independent, mass, reports = arrays
    check_train_probe(q_train, train_grad, meta)
    if test_grad.shape != test_ids.shape or not np.isfinite(test_grad).all():
        raise ValueError("expected finite TEST gradients in evaluation window order")
    order, train_means = gradient_order(q_train, train_grad)
    if opts.previous and reports["expected_train_order"] != order.tolist():
        raise ValueError("stored classifier probabilities use different environment identities")
    q_raw, gradients = anchored_test_eiil(q_train, train_grad, test_grad, steps=signature["steps"],
                                          lr=signature["lr"], seed=signature["seed"])
    anchored = q_raw[:, order]
    for q in (anchored, independent, *predictions.values()):
        if (q.shape != (len(test_ids), 2) or not np.isfinite(q).all() or np.min(q) < 0
                or not np.allclose(q.sum(1), 1., atol=1e-6)):
            raise ValueError("invalid or misaligned TEST probability matrix")
    settings = {"dataset": key.dataset, "horizon": key.horizon, "backbone": key.backbone, "exog": key.exog,
                "seed": key.seed}
    rows, contrasts = [], []
    for reference_name, q in (("train_anchored", anchored), ("test_independent", independent)):
        scores, pairs = summarize(q, predictions, test_ids, opts.block_length, opts.bootstrap, key.seed + 113, METHODS)
        for row in scores + pairs:
            row.update(settings, reference=reference_name)
        rows.extend(scores)
        contrasts.extend(pairs)
    reports.update(support_summary(anchored, predictions["M4_support"], mass))
    opts.output.mkdir(parents=True, exist_ok=True)
    write_csv(opts.output / "comparison.csv", rows)
    write_csv(opts.output / "paired_differences.csv", contrasts)
    np.savez_compressed(opts.output / "routes_test.npz", sample_id=test_ids, origin=origin, gradient=test_grad,
                        q_test_anchored=anchored, q_test_independent=independent, M4_mass=mass, **predictions)
    final = (anchored.astype(np.float64).T @ test_grad) / anchored.astype(np.float64).sum(0)
    write_json(opts.output / "metrics.json", {**settings, **reports, "A0_sha256": ref.sha256,
        "data_sha256": signature["data_sha256"], "environment": str(opts.environment),
        "train_teacher_sha256": provenance["q_sha256"], "router_sha256": provenance["router_sha256"],
        "train_rows": len(train_ids), "test_rows": len(test_ids), "block_length": opts.block_length,
        "train_gradient_means": train_means.tolist(), "joint_probe_gradients": gradients[order].tolist(),
        "test_gradient_means": final.tolist(), "test_anchored_counts": np.bincount(anchored.argmax(1), minlength=2).tolist(),
        "test_independent_counts": np.bincount(independent.argmax(1), minlength=2).tolist(),
        "label_flip_rate": float(np.mean(anchored.argmax(1) != independent.argmax(1))),
        "label_q_mae": float(np.abs(anchored - independent).mean()),
        "anchor_objective": "mean square of joint probe gradient over TRAIN + TEST, with only TEST logits optimized",
        "test_usage": "offline reference only for frozen history-only classifiers", "metrics": rows,
        "paired_differences": contrasts})
    print("COMPLETE " + str(opts.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "backbone"):
        parser.add_argument("--" + name, required=True)
    for name in ("horizon", "block-length"):
        parser.add_argument("--" + name, required=True, type=int)
    for name in ("environment", "registry", "dataset-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--a0-run")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--exog", choices=("on", "off"), default="off")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=599)
    parser.add_argument("--knn", type=int, default=32)
    opts = parser.parse_args()
    if min(opts.horizon, opts.block_length, opts.threads, opts.bootstrap, opts.knn) < 1:
        parser.error("horizon, block length, threads, bootstrap draws, and kNN must be positive")
    if opts.previous and opts.previous.resolve() == opts.output.resolve():
        parser.error("choose an output directory distinct from the archived comparison")
    run(opts)


if __name__ == "__main__":
    main()
