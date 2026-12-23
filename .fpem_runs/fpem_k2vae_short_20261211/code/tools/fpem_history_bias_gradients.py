"""Probe the repository's existing calibration gradients without fitting environments."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def chunks(length, width=256):
    for start in range(0, length, width):
        yield slice(start, min(start + width, length))


def _linear_design(x, n):
    if x is None:
        return np.ones((n, 1), dtype=np.float64)
    return np.column_stack((np.ones(n), x)).astype(np.float64, copy=False)


def _cross_products(x, y):
    cross = np.zeros((x.shape[1], y.shape[1]))
    energy = 0.
    for s in chunks(len(y)):
        cross += x[s].T @ y[s]
        energy += np.square(y[s]).sum()
    return x.T @ x, cross, energy


def _fit_path(training, validation, alphas, val_n, dims):
    gram, cross, _ = training
    vgram, vcross, venergy = validation
    reg = np.eye(len(gram))
    reg[0, 0] = 0.
    best, search = None, []
    for alpha in alphas:
        weight = np.linalg.solve(gram + alpha * reg, cross)
        error = venergy - 2 * (weight * vcross).sum() + (weight * (vgram @ weight)).sum()
        metric = max(0., error) / (val_n * dims)
        search.append((alpha, metric))
        if best is None or metric < best[0]:
            best = metric, alpha, weight
    return best, search


def _gradient_eval(x, y, weight, transform_target=None, reconstruct=None):
    sse = absolute = norm_err = dot_good = n_nonzero = entry_good = 0.
    sum_y = sum_y2 = None
    plotted = []
    for s in chunks(len(y)):
        target = y[s] if transform_target is None else transform_target(y[s])
        pred = x[s] @ weight
        if reconstruct is not None:
            pred = reconstruct(pred)
        if sum_y is None:
            sum_y, sum_y2 = np.zeros(target.shape[1]), np.zeros(target.shape[1])
        error = pred - target
        sum_y += target.sum(0)
        sum_y2 += np.square(target).sum(0)
        sse += np.square(error).sum()
        absolute += abs(error).sum()
        true_norm = np.linalg.norm(target, axis=1)
        pred_norm = np.linalg.norm(pred, axis=1)
        dot = np.einsum("ij,ij->i", target, pred)
        nonzero = true_norm > 0
        dot_good += (dot[nonzero] > 0).sum()
        n_nonzero += nonzero.sum()
        entry_good += (np.sign(target) == np.sign(pred)).sum()
        norm_err += abs(pred_norm - true_norm).sum()
        plotted.append(np.column_stack((target.sum(1), pred.sum(1), true_norm, pred_norm)))
    n, k = len(y), len(sum_y)
    sst = (sum_y2 - np.square(sum_y) / n).sum()
    return ({"vector_r2": 1. - sse / sst if sst > 0 else np.nan, "vector_mae": absolute / (n * k),
             "direction_agreement": dot_good / n_nonzero if n_nonzero else np.nan,
             "coordinate_sign_agreement": entry_good / (n * k),
             "norm_mae": norm_err / n, "nonzero_target_vectors": n_nonzero, "dimensions": k, "windows": n},
            np.vstack(plotted))


def coordinate_signs(arrays):
    rows = []
    for split, curves in arrays.items():
        _, horizon, channels = curves.shape
        pos = np.zeros((horizon, channels), dtype=np.int64)
        neg = np.zeros_like(pos)
        for s in chunks(len(curves)):
            pos += (curves[s] > 0).sum(0)
            neg += (curves[s] < 0).sum(0)
        for i in range(horizon):
            for j in range(channels):
                rows.append({"split": split, "horizon_step": i + 1, "channel_index": j,
                             "positive_fraction": pos[i, j] / len(curves),
                             "negative_fraction": neg[i, j] / len(curves),
                             "zero_fraction": (len(curves) - pos[i, j] - neg[i, j]) / len(curves)})
    return rows


def gradient_probes(x, gradients, opts):
    y = {split: g.reshape(len(g), -1) for split, g in gradients.items()}
    n, dims = y["train"].shape
    rank = min(opts.gradient_rank, n - 1, dims)
    sample = np.linspace(0, n - 1, min(n, opts.gradient_pca_rows or n), dtype=int)
    pca = None
    if rank > 0 and len(sample) > 1:
        pca = PCA(min(rank, len(sample) - 1), svd_solver="randomized", random_state=opts.seed).fit(y["train"][sample])

    def project(z):
        return (z - pca.mean_) @ pca.components_.T

    def reconstruct(scores):
        return scores @ pca.components_ + pca.mean_

    val_projected_energy = (sum(np.square(project(y["val"][s])).sum() for s in chunks(len(y["val"])))
                            if pca is not None else None)
    outputs, search, scatter = [], [], {}
    groups = [group for group in ("A", "C", "D", "E", "F", "G") if group == "A" or group in x["train"]]
    for group in groups:
        print(f"Fitting complete calibration-gradient probe {group}", flush=True)
        design = {split: _linear_design(x[split].get(group), len(y[split])) for split in y}
        tr, va = (_cross_products(design[split], y[split]) for split in ("train", "val"))
        (val_mse, alpha, weight), path = _fit_path(tr, va, opts.ridge_alphas, len(y["val"]), dims)
        metrics, sample_curves = _gradient_eval(design["test"], y["test"], weight)
        outputs.append(dict(metrics, group=group, representation="raw", alpha=alpha, val_mse=val_mse))
        search.extend({"group": group, "target": "raw", "alpha": a, "val_mse": loss} for a, loss in path)
        scatter[group] = sample_curves
        if pca is not None:
            # With a linear model, these projected sufficient statistics equal
            # fitting on all TRAIN PC scores while avoiding a second big copy.
            projected = [
                (gram, cross @ pca.components_.T - gram[:, :1] * (pca.mean_ @ pca.components_.T),
                 val_projected_energy)
                for gram, cross, _ in (tr, va)
            ]
            (val_mse, alpha, weight), path = _fit_path(*projected, opts.ridge_alphas, len(y["val"]), pca.n_components_)
            for space, target, undo in (("pca_scores", project, None), ("pca_reconstructed", None, reconstruct)):
                metrics, _ = _gradient_eval(design["test"], y["test"], weight, target, undo)
                outputs.append(dict(metrics, group=group, representation=space, alpha=alpha,
                                    val_mse_pca_scores=val_mse))
            search.extend({"group": group, "target": "pca", "alpha": a, "val_mse": loss} for a, loss in path)
    metadata = {"basis": "TRAIN-only", "deterministic_training_rows": sample.tolist(), "raw_dimensions": dims,
                "rank": pca.n_components_ if pca is not None else 0,
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist() if pca is not None else []}
    return outputs, search, scatter, metadata
