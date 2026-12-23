"""Compare history-only environment classifiers against offline TEST EIIL labels."""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn.functional import normalize

from models.predictive_env.identity_tensor_eiil import load_history_router
from models.predictive_env.original_eiil import ORIGINAL_EIIL_PROTOCOL, original_eiil_penalty
from models.predictive_env.paired_memory.memory_bank import history_key
from models.predictive_env.soft_environment_subspace import SoftEnvironmentSubspace, SubspaceConfig
from tools.fpem_environment_matching_diagnostics import agreement, purged_training_blocks, slice_blocks
from tools.fpem_streamed_invariance import _ordered_loader
from tools.fpem_tslib_data import datasets_and_loaders, load_a0, read_json
from tools.run_fpem import write_json
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry, _digest
from utils.fpem_environment_artifacts import _read


def offline_eiil(gradient, *, steps, lr, seed):
    """Reuse the fixed-probe EIIL objective on cached d(MSE_i)/dw at w=1.

    The linear-in-probe loss below gives the exact derivative used by EIIL.
    The constant and quadratic terms have zero probe derivative at w=1.
    This reference never populates the TRAIN teacher/Router registry.
    """
    gradient = torch.as_tensor(gradient, dtype=torch.float32)
    if gradient.ndim != 1 or not len(gradient) or not torch.isfinite(gradient).all():
        raise ValueError("expected one finite cached scalar probe gradient per TEST window")
    generator = torch.Generator().manual_seed(seed)
    probe = torch.ones((), requires_grad=True)
    logits = torch.randn(len(gradient), generator=generator).requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=lr)
    for _ in range(steps):
        penalty, _ = original_eiil_penalty(gradient * (probe - 1.), probe, logits)
        optimizer.zero_grad(set_to_none=True)
        (-penalty).backward(inputs=[logits])
        optimizer.step()
    first = logits.detach().sigmoid()
    return torch.stack((first, 1. - first), dim=1).numpy()


def gradient_order(q, gradient):
    """Name independent EIIL columns by their soft conditional probe gradients."""
    q = q.astype(np.float64)
    means = (q.T @ gradient) / q.sum(axis=0)
    if not np.isfinite(means).all() or np.isclose(*means, rtol=1e-8, atol=1e-10):
        raise ValueError("EIIL environment identities are indistinguishable by probe gradient")
    order = np.argsort(means)
    return order, means[order]


def read_cache(probe, split, ids, split_info, seq_len):
    path = probe / ("windows_" + split + ".npz")
    with np.load(path, allow_pickle=False) as saved:
        names = ["sample_id", "origin", "hidden"]
        if split == "train":
            names.append("gradient_scalar")
        out = {name: saved[name] for name in names}
    if (not np.array_equal(out["sample_id"], ids)
            or not np.array_equal(out["origin"], split_info["window_first_index"] + ids + seq_len)):
        raise ValueError("cached history windows do not match the TSLib split: " + split)
    return out


@torch.no_grad()
def calendar_summary(marks):
    # Same history-only calendar summaries as environment matching M3.
    marks = marks.float()
    time = torch.linspace(-1, 1, marks.shape[1])
    trend = (marks * time[None, :, None]).sum(1) / time.square().sum()
    return torch.cat((marks.mean(1), marks.std(1, unbiased=False), trend,
                      marks.diff(dim=1).abs().mean(1), marks[:, -1]), dim=1)


@torch.no_grad()
def history_inputs(dataset, ids, args, hidden, router=None, *, include_keys=True):
    keys, calendars, routes = [], [], []
    for history, _, marks, _ in _ordered_loader(dataset, ids, args):
        if include_keys:
            key = history_key(history.float(), 64)
            keys.append(normalize(key.flatten(1), dim=1))
            if router is not None:
                routes.append(router(key).softmax(-1).numpy())
        calendars.append(calendar_summary(marks))
    return (torch.cat(keys) if keys else None, {"endogenous": hidden, "exogenous": torch.cat(calendars)},
            np.concatenate(routes) if routes else None)


@torch.no_grad()
def knn_probabilities(train_keys, test_keys, q_train, k):
    """Exact cosine neighbors from TRAIN using their soft assignments."""
    teacher = torch.as_tensor(q_train.copy(), dtype=train_keys.dtype)
    probabilities = []
    nearest = []
    for query in test_keys.split(256):
        similarity, indices = (query @ train_keys.T).topk(k, dim=1, sorted=True)
        probabilities.append(teacher[indices].mean(1).numpy())
        nearest.append(similarity[:, 0].numpy())
    return np.concatenate(probabilities), np.concatenate(nearest)


def summarize(reference, predictions, ids, block_length, bootstrap, seed, methods):
    y = reference.argmax(1)
    support = np.bincount(y, minlength=2)
    both = np.all(support > 0)
    _, blocks = np.unique(ids // block_length, return_inverse=True)
    n_blocks = int(blocks.max()) + 1
    draws = np.random.default_rng(seed).integers(n_blocks, size=(bootstrap, n_blocks))
    counts = np.stack([np.bincount(blocks[y == k], minlength=n_blocks) for k in range(2)], axis=-1)
    denominator = counts[draws].sum(1)
    supported = (denominator > 0).all(1)
    rows, boot = [], {}
    for name, q in predictions.items():
        hard = q.argmax(1)
        correct = hard == y
        tp = np.stack([np.bincount(blocks[(y == k) & correct], minlength=n_blocks)
                       for k in range(2)], axis=-1)
        recall = np.divide(tp.sum(0), support, out=np.full(2, np.nan), where=support > 0)
        balanced = float(recall.mean()) if both else None
        boot[name] = (tp[draws].sum(1)[supported] / denominator[supported]).mean(1)
        have_ci = n_blocks >= 5 and supported.sum() >= 30
        ci = np.quantile(boot[name], [.025, .975]).tolist() if have_ci else [None, None]
        soft = agreement(reference, q)
        rows.append({"method": name, "accuracy": float(correct.mean()),
                     "balanced_accuracy": balanced, "balanced_ci_low": ci[0],
                     "balanced_ci_high": ci[1], "roc_auc": float(roc_auc_score(y, q[:, 1])) if both else None,
                     "recall_low_gradient": float(recall[0]) if support[0] else None,
                     "recall_high_gradient": float(recall[1]) if support[1] else None,
                     "q_mae": soft["q_mae"], "q_kl": soft["q_kl"], "n_test": len(y),
                     "reference_low": int(support[0]), "reference_high": int(support[1]),
                     "test_time_blocks": n_blocks, "usable_bootstraps": int(supported.sum())})
    differences = []
    score = {r["method"]: r["balanced_accuracy"] for r in rows}
    for a, b in itertools.combinations(methods, 2):
        ci = np.quantile(boot[a]-boot[b], [.025, .975]).tolist() if have_ci else [None, None]
        differences.append({"method_a": a, "method_b": b, "paired_balanced_delta": score[a]-score[b] if both else None,
                            "paired_ci_low": ci[0], "paired_ci_high": ci[1]})
    return rows, differences


def normalized_routes(weight, fallback):
    mass = weight.sum(1, keepdims=True)
    return np.divide(weight, mass, out=fallback.copy(), where=mass > 0)


def fit_additional_models(train_ids, span, train_features, test_features, q_train, router_q):
    config = SubspaceConfig()
    calendar = SoftEnvironmentSubspace.fit({"exogenous": train_features["exogenous"]}, q_train, config)
    pca = SoftEnvironmentSubspace.fit(train_features, q_train, config, projection="pca")
    predictions = {
        "M2_calendar_fisher": calendar.match({"exogenous": test_features["exogenous"]})["relative"].numpy(),
        "M5_pca": pca.match(test_features)["relative"].numpy(),
    }
    blocks = purged_training_blocks(train_ids, span)
    fit, cal = blocks["fit"], blocks["calibration"]
    if not len(cal):
        raise ValueError("M4 requires a separate purged TRAIN support calibration block")
    memory = SoftEnvironmentSubspace.fit(slice_blocks(train_features, fit), q_train[fit], config)
    memory.calibrate(slice_blocks(train_features, cal), q_train[cal], config)
    if not all(item["available"] for item in memory.state["calibration"]):
        raise ValueError("M4 lacks support calibration for an environment")
    matched = memory.match(test_features, use_support=True)
    relative, weight = matched["relative"].numpy(), matched["weight"].numpy()
    mass = weight.sum(1)
    predictions["M3_same_fit"] = relative
    predictions["M4_support"] = normalized_routes(weight, relative)
    predictions["Fusion"] = normalized_routes(.5 * router_q + .5 * weight, router_q)
    metadata = {
        "M4_fit_rows": len(fit), "M4_calibration_rows": len(cal), "M4_span": span,
        "M4_zero_support_fallback": "uncalibrated relative PCA/Fisher scores of the same fitted model",
        "fusion_memory_fraction": .5,
    }
    return predictions, mass, metadata


def support_summary(reference, prediction, mass, threshold=.05):
    keep = mass >= threshold
    truth = reference.argmax(1)
    selected_y = truth[keep]
    selected_p = prediction[keep].argmax(1)
    support = np.bincount(selected_y, minlength=2)
    hits = np.bincount(selected_y[selected_y == selected_p], minlength=2)
    count = np.bincount(truth, minlength=2)
    return {
        "M4_support_threshold": threshold, "M4_retained_rows": int(keep.sum()), "M4_coverage": float(keep.mean()),
        "M4_retained_class_counts": support.tolist(),
        "M4_class_coverage": [float(a/b) if b else None for a, b in zip(support, count)],
        "M4_retained_balanced_accuracy": float((hits / support).mean()) if np.all(support) else None,
        "M4_zero_support_rows": int(np.count_nonzero(mass == 0)),
    }


def additional_matches(previous, env, train_order, train_ids, test_ids, origin, block_length,
                       span, train_features, test_features, q_train):
    prior = read_json(previous / "metrics.json")
    if (prior["teacher_sha256"] != env["q_sha256"] or prior["router_sha256"] != env["router_sha256"]
            or prior["train_order"] != train_order.tolist() or prior["block_length"] != block_length):
        raise ValueError("stored TEST reference belongs to another TRAIN environment comparison")
    names = ("router", "pca_fisher", "cosine_knn", "pca_fisher_history_only", "train_majority")
    with np.load(previous / "routes_test.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["sample_id"], test_ids) or not np.array_equal(saved["origin"], origin):
            raise ValueError("stored TEST reference covers a different set of windows")
        predictions = {name: saved[name] for name in names}
        reference = saved["reference"]
        cached = {name: saved[name] for name in ("scalar_probe_gradient", "signed_forecast_bias", "nearest_cosine")}
    for q in [reference, *predictions.values()]:
        if (q.shape != (len(test_ids), 2) or not np.isfinite(q).all() or np.min(q) < 0.
                or not np.allclose(q.sum(1), 1., atol=1e-6)):
            raise ValueError("invalid cached TEST probability matrix")
    variants, mass, metadata = fit_additional_models(train_ids, span, train_features, test_features,
                                                     q_train[:, train_order], predictions["router"])
    predictions.update(variants)
    cached.update(M4_support_mass=mass, M4_kept=mass >= .05)
    metadata.update(support_summary(reference, predictions["M4_support"], mass),
                    previous_reference=str(previous), test_order=prior["test_order"],
                    test_mean_gradients=prior["test_mean_gradients"])
    return reference, predictions, cached, metadata


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(opts):
    torch.set_num_threads(opts.threads)
    probe = read_json(opts.probe / "protocol.json")
    complete = read_json(opts.probe / "complete.json")
    settings = probe["settings"]
    key = ArtifactKey(probe["backbone"], probe["dataset"], probe["horizon"], probe["exog"], settings["seed"])
    registry = ArtifactRegistry(opts.registry)
    reference = registry.resolve_a0(key, run_id=settings["a0_run"], sha256=probe["a0_sha256"])
    csv_path = Path(probe["csv"])
    digest = _digest(csv_path)
    if digest != probe["csv_sha256"] or complete["a0_sha256"] != reference.sha256:
        raise ValueError("history-bias cache is bound to different A0 or dataset content")
    cli = SimpleNamespace(data_path=csv_path.name, root_path=csv_path.parent,
                          dataset_root=csv_path.parent, gpu=-1, extract_batch_size=256,
                          a0_config=None, num_workers=0, inverse=False, a0_epochs=None,
                          a0_lr=None, patience=3, lradj="type1",
                          periodic_mode=probe["exog_source"] or "both")
    _, args = load_a0(reference.checkpoint, reference.provenance, key, cli, "cpu")
    train, train_dataset, _ = datasets_and_loaders(args, "train")
    test, test_dataset, _ = datasets_and_loaders(args, "test")
    splits = probe["splits"]
    if (not train.scale or not test.scale
            or not np.allclose(train.scaler.scale_, probe["scaling"]["train_std"], rtol=1e-10, atol=1e-12)
            or not np.allclose(train.scaler.mean_, probe["scaling"]["train_mean"], rtol=1e-10, atol=1e-12)
            or splits["train"]["window_last_index"] >= splits["test"]["window_first_index"]):
        raise ValueError("expected standardized, disjoint TRAIN and TEST histories")
    train_ids = np.arange(len(train), dtype=np.int64)
    test_ids = np.arange(len(test), dtype=np.int64)
    metadata = read_json(opts.environment / "environment_meta.json")
    signature = metadata["identity"]["signature"]
    if (opts.environment.resolve().parent != registry._key_dir(key, "environments").resolve()
            or signature["algorithm"] != ORIGINAL_EIIL_PROTOCOL or signature["env_num"] != 2
            or signature["a0_sha256"] != reference.sha256 or signature["data_sha256"] != digest
            or signature["train_scope"] != {"type": "full_TRAIN", "total_windows": len(train), "stride": 1}):
        raise ValueError("expected matching original-EIIL full TRAIN artifact")
    q_train, router_state, env = _read(opts.environment, metadata["identity"], train_ids, reused=True)
    train_cache = read_cache(opts.probe, "train", train_ids, splits["train"], args.seq_len)
    test_cache = read_cache(opts.probe, "test", test_ids, splits["test"], args.seq_len)
    train_gradient = train_cache["gradient_scalar"]
    archived_gradients = metadata["fit_metadata"]["teacher"]["environment_gradients"]
    np.testing.assert_allclose(q_train.T @ train_gradient / len(train), archived_gradients,
                               rtol=5e-5, atol=2e-6)
    train_order, train_means = gradient_order(q_train, train_gradient)
    print(f"{key.backbone}/{key.dataset}-{key.horizon}: {len(train)} TRAIN, {len(test)} TEST", flush=True)
    methods = ("router", "pca_fisher", "cosine_knn")
    if opts.reuse_reference:
        _, features, _ = history_inputs(train_dataset, train_ids, args, train_cache["hidden"], include_keys=False)
        _, test_features, _ = history_inputs(test_dataset, test_ids, args, test_cache["hidden"], include_keys=False)
        test_reference, predictions, arrays, report = additional_matches(
            opts.reuse_reference, env, train_order, train_ids, test_ids, test_cache["origin"],
            opts.block_length, args.seq_len + args.pred_len, features, test_features, q_train)
        methods += ("M2_calendar_fisher", "M5_pca", "M4_support", "Fusion")
    else:
        keys, features, _ = history_inputs(train_dataset, train_ids, args, train_cache["hidden"])
        query, test_features, router_q = history_inputs(test_dataset, test_ids, args, test_cache["hidden"],
                                                       load_history_router(router_state))
        cosine_q, nn_similarity = knn_probabilities(keys, query, q_train, opts.knn)
        del keys, query
        matching = SoftEnvironmentSubspace.fit(features, q_train)
        endogenous = SoftEnvironmentSubspace.fit({"endogenous": features["endogenous"]}, q_train)
        predictions = {"router": router_q, "pca_fisher": matching.match(test_features)["relative"].numpy(),
                       "cosine_knn": cosine_q,
                       "pca_fisher_history_only": endogenous.match({"endogenous": test_features["endogenous"]})[
                           "relative"].numpy()}
        train_majority = np.bincount(q_train.argmax(1), minlength=2).argmax()
        predictions["train_majority"] = np.broadcast_to(np.eye(2)[train_majority], (len(test), 2))
        predictions = {name: values[:, train_order] for name, values in predictions.items()}
        print("History-only predictions finished. Fitting offline TEST EIIL reference.", flush=True)
        # Open future-dependent TEST arrays only after the classifiers have predicted.
        with np.load(opts.probe / "windows_test.npz", allow_pickle=False) as cached:
            test_gradient, bias = cached["gradient_scalar"], cached["bias"]
        test_reference = offline_eiil(test_gradient, steps=signature["steps"], lr=signature["lr"], seed=signature["seed"])
        test_order, test_means = gradient_order(test_reference, test_gradient)
        test_reference = test_reference[:, test_order]
        arrays = {"scalar_probe_gradient": test_gradient, "signed_forecast_bias": bias, "nearest_cosine": nn_similarity}
        report = {"test_order": test_order.tolist(), "test_mean_gradients": test_means.tolist()}
    rows, differences = summarize(test_reference, predictions, test_ids, opts.block_length,
                                  opts.bootstrap, signature["seed"] + 113, methods)
    case = {"dataset": key.dataset, "horizon": key.horizon, "backbone": key.backbone,
            "exog": key.exog, "seed": key.seed}
    for row in rows + differences:
        row.update(case)
    opts.output.mkdir(parents=True, exist_ok=True)
    write_csv(opts.output / "comparison.csv", rows)
    write_csv(opts.output / "paired_differences.csv", differences)
    np.savez_compressed(opts.output / "routes_test.npz", sample_id=test_ids, origin=test_cache["origin"],
                        reference=test_reference, **arrays, **predictions)
    write_json(opts.output / "metrics.json", {**case, "a0_sha256": reference.sha256, "csv_sha256": digest,
        "probe": str(opts.probe), "environment": str(opts.environment), "router_sha256": env["router_sha256"],
        "teacher_sha256": env["q_sha256"], "train_order": train_order.tolist(),
        "train_mean_gradients": train_means.tolist(), **report,
        "eiil_steps": signature["steps"], "eiil_lr": signature["lr"], "knn": opts.knn,
        "train_rows": len(train), "block_length": opts.block_length,
        "reference": "offline TEST scalar-probe EIIL; columns ordered by soft conditional gradient",
        "predictions": "history-only methods fitted and calibrated on TRAIN",
        "time_range": splits["test"], "metrics": rows, "paired_differences": differences})
    print("COMPLETE " + str(opts.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "environment", "registry", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--block-length", required=True, type=int)
    parser.add_argument("--reuse-reference", type=Path, help="run M2/M4/M5/Fusion against a prior TEST comparison")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=599)
    parser.add_argument("--knn", type=int, default=32)
    opts = parser.parse_args()
    if min(opts.block_length, opts.threads, opts.knn, opts.bootstrap) < 1:
        parser.error("block length, threads, kNN, and bootstrap draws must be positive")
    if opts.reuse_reference and opts.reuse_reference.resolve() == opts.output.resolve():
        parser.error("choose a separate output directory from --reuse-reference")
    run(opts)


if __name__ == "__main__":
    main()
