"""Fit and replay the shared variation head with TRAIN environment supervision."""
from __future__ import annotations

from itertools import product

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import (
    EnvironmentLinearCorrection, correction_design, observed_context,
)
from models.predictive_env.environment_confidence import LinearVariationCorrection, confidence_variation_loss
from models.predictive_env.environment_guided import SharedVariationCorrection, variation_loss
from models.predictive_env.entropy_weighted_r3 import validate_environment_probabilities
from tools.fpem_ablation_stages import _device, dump, mse_mae


def design_windows(record, anchor, ids, channels, exog_dim):
    rows = (ids[:, None] * channels + np.arange(channels)).reshape(-1)
    x = correction_design(anchor[rows], record["key"][rows])
    if exog_dim:
        marks = np.asarray(record.get("history_exog"), np.float32)
        if marks.shape != (len(anchor) // channels, exog_dim):
            raise ValueError("shared variation requires aligned known historical exogenous features")
        x = np.concatenate((x, np.repeat(marks[ids], channels, axis=0)), axis=1)
    return rows, x


def confidence_design_windows(record, ids, channels, exog_dim):
    """Frozen history representation, variable statistics, and known history exogenous cues."""
    n = len(record["key"]) // channels
    rows = (ids[:, None] * channels + np.arange(channels)).reshape(-1)
    history = np.asarray(record["factor_history"], np.float32)
    if history.ndim != 2 or len(history) != n:
        raise ValueError("linear correction requires a frozen history representation for every window")
    key = np.asarray(record["key"][rows], np.float32)
    fields = [np.repeat(history[ids], channels, axis=0), observed_context(key),
              record["shift"][rows], record["ratio"][rows]]
    if exog_dim:
        marks = np.asarray(record.get("history_exog"), np.float32)
        if marks.shape != (n, exog_dim):
            raise ValueError("linear correction requires aligned historical exogenous features")
        fields.append(np.repeat(marks[ids], channels, axis=0))
    return rows, np.ascontiguousarray(np.concatenate(fields, axis=1), dtype=np.float32)


def _full_environment_centers(design, targets, anchor, q, mass, channels, input_dim,
                              device, batch_size):
    """Full-TRAIN means for exact alignment with an affine head at each update."""
    envs = q.shape[1]
    feature_sum = torch.zeros(envs, channels * input_dim, dtype=torch.float64)
    target_sum = torch.zeros(envs, channels * targets.shape[1], dtype=torch.float64)
    for start in range(0, len(q), batch_size):
        ids = np.arange(start, min(start + batch_size, len(q)))
        rows, features = design(ids)
        weight = q[ids].double().T
        residual = targets[rows] - anchor[rows]
        feature_sum.addmm_(weight, torch.from_numpy(features).reshape(len(ids), -1).double())
        target_sum.addmm_(weight, torch.from_numpy(residual).reshape(len(ids), -1).double())
    active = mass > 0
    div = mass[active].double()[:, None]
    feature_mean = (feature_sum[active] / div).reshape(-1, channels, input_dim)
    target_mean = (target_sum[active] / div).reshape(-1, channels, targets.shape[1])
    return feature_mean.float().to(device), target_mean.float().to(device), float(active.float().mean())


@torch.no_grad()
def predict_shared_r3(model, record, anchor, channels, device, batch_size=64):
    n = len(anchor) // channels
    batch_size = min(batch_size, max(1, 1024 // channels))
    output = np.empty_like(anchor)
    for start in range(0, n, batch_size):
        ids = np.arange(start, min(start + batch_size, n))
        if isinstance(model, LinearVariationCorrection):
            rows, x = confidence_design_windows(record, ids, channels, model.config["exog_dim"])
        else:
            rows, x = design_windows(record, anchor, ids, channels, model.config["exog_dim"])
        output[rows] = model(torch.from_numpy(x).to(device)).cpu().numpy()
    return output


def fit_guided_r3(cli, records, teacher_q, anchor, channels, path, *, fit_anchor=None):
    from tools.fpem_identity_entropy_stages import _grid

    device = _device(cli)
    train = records["A"]
    selection = cli.selection_split
    selected = records[selection]
    if selection != "val":
        raise ValueError("training-only environment guidance requires VAL selection")
    q = validate_environment_probabilities(torch.as_tensor(teacher_q)).cpu()
    if len(q)*channels != len(train["y"]):
        raise ValueError("R3 environment supervision must match the TRAIN windows")
    mass_cpu = q.sum(0)
    mass = mass_cpu.to(device)
    fit_anchor = anchor["A"] if fit_anchor is None else fit_anchor
    exog_dim = train["history_exog"].shape[1] if "history_exog" in train else 0
    confidence_enabled = cli.r3_training == "environment_confidence"
    def design(ids):
        if confidence_enabled:
            return confidence_design_windows(train, ids, channels, exog_dim)
        return design_windows(train, anchor["A"], ids, channels, exog_dim)
    _, example = design(np.arange(1))
    input_dim, horizon = example.shape[1], train["y"].shape[1]
    path.mkdir(parents=True, exist_ok=False)
    train_batch = max(1, cli.batch_size // channels)
    teacher_enabled = cli.r3_training == "environment_distill"
    centers = _grid(cli.r3_env_center)
    if confidence_enabled and any(centers):
        mean_z, mean_residual, active_fraction = _full_environment_centers(
            design, train["y"], fit_anchor, q, mass_cpu, channels, input_dim,
            device, min(128, train_batch))
    trials, best = [], None
    for balance, center, lr in product(_grid(cli.r3_env_balance), centers,
                                        _grid(cli.variation_lrs, positive=True)):
        torch.manual_seed(cli.seed)
        head = LinearVariationCorrection if confidence_enabled else SharedVariationCorrection
        model = head(input_dim, horizon, exog_dim).to(device)
        teacher = (EnvironmentLinearCorrection(input_dim, horizon, q.shape[1]).to(device)
                   if teacher_enabled else None)
        params = list(model.parameters()) + (list(teacher.parameters()) if teacher is not None else [])
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
        trace = []
        for epoch in range(cli.epochs + 1):
            delta = predict_shared_r3(model.eval(), selected, anchor[selection], channels, device)
            score = mse_mae(anchor[selection] + delta, selected["y"])["mse"]
            info = {"lr":lr, "balance":balance, "center":center, "epoch":epoch,
                    "selection_mse":score, "selection_split":selection, "r3_training":cli.r3_training}
            if confidence_enabled:
                info.update(confidence_shrinkage=cli.r3_conf_shrinkage, center_protocol="full_TRAIN")
            trace.append(info)
            if best is None or score < best[0] - 1e-10:
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                bundle = {"config":dict(model.config), "state_dict":state}
                if confidence_enabled:
                    bundle["head_type"] = "environment_confidence"
                best = score, bundle, dict(info)
            if epoch == cli.epochs:
                break
            model.train()
            total = {}
            order = np.random.RandomState(cli.seed + epoch).permutation(len(q))
            limit = getattr(cli,"r3_batches_per_epoch",None)
            if limit is not None:
                order = order[:limit * train_batch]
            for start in range(0, len(order), train_batch):
                ids = order[start:start+train_batch]
                rows, features = design(ids)
                x = torch.from_numpy(features).to(device)
                residual = torch.from_numpy(train["y"][rows] - fit_anchor[rows]).to(device)
                delta = model(x)
                weights = q[ids].to(device)
                delta_window = delta.reshape(len(ids), channels, -1).transpose(1, 2)
                residual_window = residual.reshape(len(ids), channels, -1).transpose(1, 2)
                if confidence_enabled:
                    alignment = ((mean_residual - model(mean_z)).square().mean() * active_fraction
                                 if center else delta.new_zeros(()))
                    fit, diagnostics = confidence_variation_loss(
                        delta_window, residual_window, weights, mass, len(q),
                        balance=balance, center=center, shrinkage=cli.r3_conf_shrinkage,
                        center_loss=alignment)
                else:
                    fit, diagnostics = variation_loss(
                        delta_window, residual_window, weights, mass, len(q), balance=balance, center=center)
                if teacher is not None:
                    row_weights = weights.repeat_interleave(channels, dim=0)
                    experts, soft, _ = teacher(x, row_weights)
                    teacher_loss = ((experts - residual[:, None]).square().mean(-1) * row_weights).sum(1).mean()
                    distillation = (delta - soft.detach()).square().mean()
                    fit = fit + teacher_loss + cli.r3_distill_weight * distillation
                    diagnostics.update(teacher_mse=teacher_loss.detach(), distillation_mse=distillation.detach())
                if not torch.isfinite(fit):
                    raise FloatingPointError("nonfinite shared variation loss")
                optimizer.zero_grad(set_to_none=True)
                fit.backward()
                optimizer.step()
                for name, value in diagnostics.items():
                    total[name] = total.get(name, 0.) + float(value) * len(ids)
            info["train_diagnostics"] = {k: v / len(order) for k, v in total.items()}
        trials.append(trace)
        dump(path / "search.json", {"trials":trials, "selected":best[2]})
    return best[1], best[2]
