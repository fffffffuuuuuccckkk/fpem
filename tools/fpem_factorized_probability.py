"""Strict forward-holdout training for the shared gradient-factor FPEM option.

The invariant F03 model is fitted on the early point-fit TRAIN prefix.  The
factor predictor is supervised by A0 gradient responses on that same prefix.
A later purged TRAIN block fits one shared correction and one conditional Flow.
No environment router, per-environment expert, or per-environment Flow is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models.predictive_env.factorized_mapping import (
    environment_balanced_gradient_pca,
    project_gradient_factors,
    fit_factor_predictor,
    fit_shared_correction,
    point_metrics,
    crps_from_samples,
)
from models.predictive_env.factor_conditioned_flow import FactorConditionedResidualFlow


def _flat_to_sequence(flat, channels):
    value = np.asarray(flat, dtype=np.float32)
    if value.ndim != 2 or value.shape[0] % int(channels):
        raise ValueError("flat forecast rows must be [window,channel]")
    return value.reshape(-1, int(channels), value.shape[-1]).transpose(0, 2, 1).copy()


def _decode_record(record, channels, prefix, full, shared):
    if "f03" not in record:
        raise ValueError("factorized residual fitting requires the frozen F03 forecast")
    invariant_prefix = np.asarray(record["f03"], np.float32) + np.asarray(record["shift"], np.float32)
    truth_prefix = np.asarray(record["y"], np.float32) + np.asarray(record["shift"], np.float32)
    invariant_full = shared.prefix_to_tslib(invariant_prefix, record["channel"], prefix, full)
    truth_full = shared.prefix_to_tslib(truth_prefix, record["channel"], prefix, full)
    return _flat_to_sequence(invariant_full, channels), _flat_to_sequence(truth_full, channels)


def _normalized_features(values, mean, scale):
    return np.nan_to_num(
        (np.asarray(values, dtype=np.float32) - mean) / scale,
        nan=0.0, posinf=0.0, neginf=0.0,
    ).astype(np.float32, copy=False)


@torch.no_grad()
def _evaluate_flow(model, features, factors, point, truth, *, device,
                   samples, steps, batch_size, chunk_size, seed,
                   save_path=None):
    n, horizon, channels = truth.shape
    generator = torch.Generator(device=device).manual_seed(int(seed))
    saved = (np.empty((n, samples, horizon, channels), dtype=np.float32)
             if save_path is not None else None)
    total, count = 0.0, 0
    model.eval()
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        z = torch.from_numpy(features[start:stop]).to(device)
        a = torch.from_numpy(factors[start:stop]).to(device)
        residual = model.sample(
            z, a, num_samples=samples, generator=generator,
            chunk_size=chunk_size, steps=steps,
        )
        paths = residual.permute(0, 1, 3, 2).cpu().numpy()
        paths = paths + point[start:stop, None]
        target = truth[start:stop]
        score = crps_from_samples(paths, target)
        elements = target.size
        total += score * elements
        count += elements
        if saved is not None:
            saved[start:stop] = paths.astype(np.float32, copy=False)
    if saved is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, saved)
    return total / max(count, 1), saved


def _train_factor_flow(
    train_features, train_factors, train_residual,
    val_features, val_factors, val_point, val_truth,
    *, channels, pred_len, cli, device,
):
    best = None
    trace = []
    factor_scale = np.maximum(
        np.sqrt(np.mean(np.square(np.asarray(train_factors, dtype=np.float64)), axis=0)),
        1e-6,
    ).astype(np.float32)
    for lr in cli.flow_lrs:
        torch.manual_seed(int(cli.seed))
        if torch.device(device).type == "cuda":
            torch.cuda.manual_seed_all(int(cli.seed))
        model = FactorConditionedResidualFlow(
            feature_dim=train_features.shape[1],
            factor_dim=train_factors.shape[1],
            channels=channels,
            pred_len=pred_len,
            patch_len=cli.flow_patch_len,
            condition_dim=cli.factor_flow_dim,
            hidden_dim=cli.factor_flow_hidden,
            sigma0=cli.factor_flow_sigma0,
            factor_condition_scale=factor_scale,
        ).to(device)
        # Keep raw PCA coefficients for the covariance formula, but initialize
        # each W column on the inverse scale of its corresponding factor.
        with torch.no_grad():
            column_scale = 1.0 / (
                np.sqrt(channels * pred_len) * torch.as_tensor(factor_scale, device=device)
            )
            model.W_epsilon.copy_(
                torch.randn_like(model.W_epsilon) * column_scale[None, :]
            )
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-5)
        for epoch in range(1, int(cli.flow_epochs) + 1):
            model.train()
            order = np.random.RandomState(int(cli.seed) + epoch).permutation(len(train_features))
            total_loss, seen = 0.0, 0
            for offset in range(0, len(order), int(cli.flow_batch_size)):
                ids = order[offset:offset + int(cli.flow_batch_size)]
                z = torch.from_numpy(train_features[ids]).to(device)
                a = torch.from_numpy(train_factors[ids]).to(device)
                target = torch.from_numpy(train_residual[ids]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model.training_loss(z, a, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite factor-conditioned Flow loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite factor-conditioned Flow gradient")
                optimizer.step()
                total_loss += float(loss.detach()) * len(ids)
                seen += len(ids)
            val_crps, _ = _evaluate_flow(
                model, val_features, val_factors, val_point, val_truth,
                device=device, samples=cli.flow_val_samples, steps=cli.flow_steps,
                batch_size=cli.flow_batch_size, chunk_size=cli.flow_chunk_size,
                seed=int(cli.seed) + 601,
            )
            entry = {
                "lr": float(lr), "epoch": epoch,
                "train_loss": total_loss / max(seen, 1),
                "val_CRPS": float(val_crps),
            }
            trace.append(entry)
            if best is None or val_crps < best["val_CRPS"]:
                best = {
                    "val_CRPS": float(val_crps),
                    "lr": float(lr),
                    "epoch": epoch,
                    "state_dict": {k: v.detach().cpu().clone()
                                   for k, v in model.state_dict().items()},
                }
    if best is None:
        raise RuntimeError("factor-conditioned Flow did not produce a selected checkpoint")
    selected = FactorConditionedResidualFlow(
        feature_dim=train_features.shape[1],
        factor_dim=train_factors.shape[1],
        channels=channels,
        pred_len=pred_len,
        patch_len=cli.flow_patch_len,
        condition_dim=cli.factor_flow_dim,
        hidden_dim=cli.factor_flow_hidden,
        sigma0=cli.factor_flow_sigma0,
        factor_condition_scale=factor_scale,
    ).to(device)
    selected.load_state_dict(best["state_dict"], strict=True)
    selected.eval().requires_grad_(False)
    return selected, {
        "selected_lr": best["lr"],
        "selected_epoch": best["epoch"],
        "val_CRPS": best["val_CRPS"],
        "factor_condition_scale": factor_scale.tolist(),
        "trace": trace,
        "sampling": {
            "test_draws": int(cli.flow_samples),
            "val_draws": int(cli.flow_val_samples),
            "steps": int(cli.flow_steps),
            "chunk_size": int(cli.flow_chunk_size),
        },
    }


def run_factorized_probability(
    cli, *, config, base, scaled, parts, prefix, full, output,
    pilot, model, a0_sha, a0_info, device, shared,
):
    """Run the factorized option inside the existing strict probability protocol."""
    from tools.fpem_identity_entropy_stages import teacher_from_record
    from tools.fpem_full_model_f03 import fit_full_model_f03, load_full_f03

    if cli.f03_scope != "full":
        raise ValueError("factor_conditioned requires full-model F03 invariance")
    if cli.selection_split != "val":
        raise ValueError("factor_conditioned uses VAL selection and TEST report-only")
    if cli.flow_samples != 100:
        raise ValueError("factor_conditioned TEST evaluation requires exactly 100 trajectories")
    if cli.resume:
        raise ValueError("factor_conditioned currently requires a fresh run-id; resume is not enabled")

    root = Path(output) / "factor_conditioned"
    root.mkdir(parents=True, exist_ok=False)
    channels, pred_len = int(config.enc_in), int(config.pred_len)
    fit_ids = np.arange(*parts["point_fit"], cli.train_stride)
    inner_ids = np.arange(*parts["point_select"], cli.val_stride)
    flow_ids = np.arange(*parts["flow_fit"], cli.train_stride)
    val_ids = np.arange(len(base["val"]), dtype=np.int64)
    test_ids = np.arange(len(base["test"]), dtype=np.int64)

    # Stage 1a: discover soft environments and gradient factors on point-fit TRAIN only.
    fit_record = shared.extract(
        model, scaled["train"], fit_ids, pilot, device,
        need_design=False, need_factor_features=True,
    )
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("prefix A0 must remain frozen during gradient-factor extraction")
    teacher_q, teacher_info = teacher_from_record(
        fit_record, channels, cli, source_split="train"
    )
    pca = environment_balanced_gradient_pca(
        fit_record, teacher_q, channels,
        factor_dim=cli.factor_dim,
        chunk_size=cli.factor_pca_chunk_size,
        oversample=cli.factor_pca_oversample,
        power_iterations=cli.factor_pca_power_iterations,
        seed=cli.seed,
    )
    inner_record = shared.extract(
        model, scaled["train"], inner_ids, pilot, device,
        need_design=False, need_factor_features=True,
    )
    inner_factor_targets = project_gradient_factors(
        inner_record, pca["center"], pca["basis"], channels,
        chunk_size=cli.factor_pca_chunk_size,
    )

    factor_model, factor_mean, factor_scale, factor_predict, factor_info = fit_factor_predictor(
        fit_record["factor_z"], pca["labels"],
        inner_record["factor_z"], inner_factor_targets,
        hidden_dim=cli.factor_hidden,
        epochs=cli.factor_epochs,
        lr=cli.factor_lr,
        weight_decay=cli.factor_weight_decay,
        batch_size=cli.factor_batch_size,
        seed=cli.seed,
        device=device,
    )
    factor_dim = int(pca["basis"].shape[1])

    # Stage 1b: fit the invariant forecaster directly with TRAIN teacher q.
    # No SampleHistoryRouter is created or used in this branch.
    full_context = {
        "A": scaled["train"],
        "val": scaled["train"],
    }
    f03_state, f03_info = fit_full_model_f03(
        cli, model, full_context,
        {"A": fit_ids, "val": inner_ids},
        {"A": teacher_q}, device, root / "invariant_f03",
        pred_len=pred_len, selection_split="val",
    )
    invariant_model = load_full_f03(model, f03_state).to(device)
    invariant_model.eval().requires_grad_(False)
    point_bundle = {"components": {"full_model": f03_state}, "channels": channels,
                    "variant": "F03", "f03_scope": "full"}

    def collect(split, indices):
        record = shared.extract(
            model, scaled[split], indices, pilot, device,
            need_design=False, need_factor_features=True,
        )
        record = shared.attach_replay(
            record, point_bundle, model, scaled[split], indices,
            device, pilot, model=invariant_model,
        )
        invariant, truth = _decode_record(record, channels, prefix, full, shared)
        factors = factor_predict(record["factor_z"])
        return record, invariant, truth, factors

    # Stage 2: fit one shared D on a later, purged TRAIN block.
    flow_record, invariant_train, truth_train, factors_train = collect("train", flow_ids)
    q_variation, q_variation_info = teacher_from_record(
        flow_record, channels, cli, source_split="train"
    )
    residual_train = truth_train - invariant_train
    alpha_grid = tuple(dict.fromkeys(
        float(value) for value in str(cli.factor_ridge_alphas).split(",")
    ))
    if not alpha_grid or any(not np.isfinite(value) or value < 0 for value in alpha_grid):
        raise ValueError("factor_ridge_alphas must be a nonempty nonnegative grid")

    val_record, invariant_val, truth_val, factors_val = collect("val", val_ids)
    best_correction = None
    correction_trials = []
    for alpha in alpha_grid:
        matrix, correction_info = fit_shared_correction(
            factors_train, residual_train.reshape(len(residual_train), -1),
            q_variation, alpha,
        )
        delta_val = (factors_val @ matrix.T).reshape(len(factors_val), pred_len, channels)
        corrected_val = invariant_val + delta_val
        score = point_metrics(corrected_val, truth_val)["mse"]
        entry = {**correction_info, "val_point_mse": score}
        correction_trials.append(entry)
        if best_correction is None or score < best_correction["val_point_mse"]:
            best_correction = {**entry, "matrix": matrix}
    correction_matrix = best_correction["matrix"]
    delta_train = (factors_train @ correction_matrix.T).reshape(
        len(factors_train), pred_len, channels
    )
    delta_val = (factors_val @ correction_matrix.T).reshape(
        len(factors_val), pred_len, channels
    )
    point_train = invariant_train + delta_train
    point_val = invariant_val + delta_val
    epsilon_train = truth_train - point_train

    z_train = _normalized_features(flow_record["factor_z"], factor_mean, factor_scale)
    z_val = _normalized_features(val_record["factor_z"], factor_mean, factor_scale)
    epsilon_train_ct = epsilon_train.transpose(0, 2, 1).copy()

    # Stage 3: one Flow, with the same signed factors controlling its base covariance.
    flow_model, flow_info = _train_factor_flow(
        z_train, factors_train, epsilon_train_ct,
        z_val, factors_val, point_val, truth_val,
        channels=channels, pred_len=pred_len, cli=cli, device=device,
    )

    # TEST is first read after all model and hyperparameter selection is complete.
    test_record, invariant_test, truth_test, factors_test = collect("test", test_ids)
    delta_test = (factors_test @ correction_matrix.T).reshape(
        len(factors_test), pred_len, channels
    )
    point_test = invariant_test + delta_test
    z_test = _normalized_features(test_record["factor_z"], factor_mean, factor_scale)

    val_crps, _ = _evaluate_flow(
        flow_model, z_val, factors_val, point_val, truth_val,
        device=device, samples=cli.flow_val_samples, steps=cli.flow_steps,
        batch_size=cli.flow_batch_size, chunk_size=cli.flow_chunk_size,
        seed=int(cli.seed) + 701,
    )
    sample_path = root / "test_samples.npy" if cli.save_flow_samples else None
    test_crps, _ = _evaluate_flow(
        flow_model, z_test, factors_test, point_test, truth_test,
        device=device, samples=100, steps=cli.flow_steps,
        batch_size=cli.flow_batch_size, chunk_size=cli.flow_chunk_size,
        seed=int(cli.seed) + 703, save_path=sample_path,
    )

    metrics = {
        "protocol": "factor_conditioned_shared_variation_flow_v1",
        "A0_sha256": a0_sha,
        "point_fit_windows": int(len(fit_ids)),
        "point_select_windows": int(len(inner_ids)),
        "flow_fit_windows": int(len(flow_ids)),
        "val_windows": int(len(val_ids)),
        "test_windows": int(len(test_ids)),
        "invariant": {
            "val": point_metrics(invariant_val, truth_val),
            "test": point_metrics(invariant_test, truth_test),
            "F03_selection": f03_info,
        },
        "factor_extraction": {
            "pca": pca["info"],
            "teacher_q": teacher_info,
            "predictor": factor_info,
            "factor_dim": factor_dim,
        },
        "variation": {
            "selected_ridge_alpha": best_correction["ridge_alpha"],
            "val_point_mse": best_correction["val_point_mse"],
            "trials": correction_trials,
            "train_q": q_variation_info,
            "val": point_metrics(point_val, truth_val),
            "test": point_metrics(point_test, truth_test),
        },
        "flow": {
            **flow_info,
            "val_CRPS": float(val_crps),
            "test_CRPS": float(test_crps),
            "test_samples": 100,
            "sampling_protocol": "one_factor_conditioned_low_rank_gaussian_prior_one_shared_flow",
        },
        "prediction_units": "TSLib_full_TRAIN_standardized",
        "selection": "early point-fit/point-select TRAIN; later purged TRAIN for D and Flow; VAL selection; TEST report-only",
        "environment_router": False,
        "environment_experts": False,
        "flow_experts": False,
    }
    shared.write_json(root / "metrics.json", metrics)

    payload = {
        "format": "fpem_factor_conditioned_v1",
        "A0_sha256": a0_sha,
        "prediction_units": "TSLib_full_TRAIN_standardized",
        "invariant_f03_state_dict": {
            key: value.detach().cpu().clone() for key, value in f03_state.items()
        },
        "gradient_center": pca["center"],
        "gradient_basis": pca["basis"],
        "gradient_eigenvalues": pca["eigenvalues"],
        "factor_input_mean": factor_mean,
        "factor_input_scale": factor_scale,
        "factor_predictor_config": factor_model.config(),
        "factor_predictor_state_dict": {
            key: value.detach().cpu().clone() for key, value in factor_model.state_dict().items()
        },
        "correction_matrix": correction_matrix,
        "flow_config": flow_model.config(),
        "flow_state_dict": {
            key: value.detach().cpu().clone() for key, value in flow_model.state_dict().items()
        },
        "provenance": {
            "point_fit_sample_ids": fit_ids,
            "point_select_sample_ids": inner_ids,
            "flow_fit_sample_ids": flow_ids,
            "A0_sha256": a0_sha,
            "factor_teacher": teacher_info,
            "variation_teacher": q_variation_info,
            "selection": metrics["selection"],
        },
    }
    shared.atomic_torch_save(payload, root / "factorized_checkpoint.pt")
    shared.write_json(Path(output) / "metrics.json", metrics)
    shared.write_json(Path(output) / "factorized_summary.json", {
        "checkpoint": str((root / "factorized_checkpoint.pt").resolve()),
        "checkpoint_sha256": shared.sha256(root / "factorized_checkpoint.pt"),
        "metrics": metrics,
        "test_samples_saved": bool(sample_path),
    })
    (Path(output) / "complete").write_text("complete\n", encoding="utf-8")
    print("Complete factor-conditioned FPEM:", root, flush=True)
    return metrics
