"""Run M0–M5 soft environment matching against an immutable FPEM A0 and EIIL pair."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.predictive_env.identity_tensor_eiil import fit_history_router, load_history_router, router_history_features
from models.predictive_env.soft_environment_subspace import (
    SoftEnvironmentSubspace, SubspaceConfig, fuse_routes, history_features, r3_route_weights,
)
from tools.fpem_environment_matching_diagnostics import (
    agreement, leave_one_environment_out, make_plots, purged_training_blocks, slice_blocks,
)
from tools.fpem_identity_entropy_stages import SCHEMA, _router_settings, _fit_entropy_r3
from tools.fpem_streamed_invariance import _ordered_loader, environment_for_dataset
from tools.fpem_tslib_data import datasets_and_loaders, load_trusted_checkpoint
from tools.run_fpem import a0_for_run, parse_args as parse_fpem_args, write_json
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry
from utils.fpem_evaluation import ForecastMetricAccumulator


VARIANT = "EnvironmentMatching"
MEMORY_MODES = {"M1": (("endogenous",), "fisher"), "M2": (("exogenous",), "fisher"),
                "M3": (("endogenous", "exogenous"), "fisher"), "M5": (("endogenous", "exogenous"), "pca")}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--matching-help", action="store_true", help="print matching-specific options")
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--pca-explained-variance", type=float, default=.99)
    parser.add_argument("--fisher-dim", type=int)
    parser.add_argument("--fisher-ridge", type=float, default=.001)
    parser.add_argument("--covariance-shrinkage", type=float, default=.1)
    parser.add_argument("--covariance-floor", type=float, default=1e-8)
    parser.add_argument("--matching-temperature", type=float, default=1.)
    parser.add_argument("--support-knots", type=int, default=512)
    parser.add_argument("--min-calibration-effective", type=float, default=16.)
    parser.add_argument("--support-threshold", type=float, default=.05)
    parser.add_argument("--loeo-affiliation", type=float, default=.8)
    parser.add_argument("--memory-fraction", type=float, default=.5)
    parser.add_argument("--matching-mode", choices=("router", "memory", "fusion"), default="memory")
    parser.add_argument("--match-stride", type=int, default=1, help="report a named pilot with subsampled windows")
    parser.add_argument("--matching-threads", type=int, default=4)
    parser.add_argument("--disable-support-calibration", action="store_true")
    parser.add_argument("--matching-anchor-run", help="existing immutable full-model F03 run")
    parser.add_argument("--matching-r3-run", help="existing immutable F03+R3 or R3 run")
    parser.add_argument("--matching-r3-variant", choices=("F03+R3", "R3"), default="F03+R3")
    parser.add_argument("--fit-r3-control", action="store_true", help="fit the existing R3 once with the original Router as a fixed comparison")
    parser.add_argument("--matching-flow-exports", type=Path, help="existing validated whole-system OOF export")
    parser.add_argument("--matching-flow-checkpoint", type=Path, help="matching frozen Gaussian-prior Flow best.pt")
    parser.add_argument("--matching-flow-batch-size", type=int, default=8)
    opts, base = parser.parse_known_args(argv)
    if opts.matching_help:
        parser.print_help()
        parser.exit()
    if opts.matching_r3_run and (opts.matching_anchor_run or opts.fit_r3_control):
        parser.error("an existing R3 run supplies its own anchor")
    if bool(opts.matching_flow_exports) != bool(opts.matching_flow_checkpoint):
        parser.error("Flow replay needs both the existing export and its checkpoint")
    if opts.matching_flow_exports and opts.match_stride != 1:
        parser.error("Gaussian-prior Flow reporting uses every TEST window")
    if (min(opts.match_stride, opts.matching_threads, opts.matching_flow_batch_size) < 1
            or not 0 < opts.support_threshold < 1 or not .5 < opts.loeo_affiliation < 1
            or not 0 <= opts.memory_fraction <= 1):
        parser.error("invalid stride, CPU threads, or matching thresholds")
    cli = parse_fpem_args([*base, "--mode", "environment", "--variants", "A0"])
    if cli.inverse:
        parser.error("this comparison uses the registry's dataset-standardized TSLib units")
    return cli, opts


@torch.no_grad()
def extract_histories(backbone, dataset, ids, args, device, router):
    from tools.run_fpem_dppm_g1_r3_full import history_key

    features, summaries, routes = {}, [], []
    for history, _, historical_marks, _ in _ordered_loader(dataset, ids, args):
        history = history.to(device=device, dtype=torch.float32)
        historical_marks = historical_marks.to(device=device, dtype=history.dtype)
        for name, values in history_features(backbone, history, historical_marks).items():
            features.setdefault(name, []).append(values.cpu().numpy())
        summary = router_history_features(history_key(history, 64).cpu())
        summaries.append(summary.numpy())
        routes.append(router.network(summary).softmax(dim=-1).numpy())
    return {name: np.concatenate(parts) for name, parts in features.items()}, np.concatenate(summaries), np.concatenate(routes)


def _fit_memories(features, teacher, blocks, config, opts, device):
    memories = {}
    for name, (keys, projection) in MEMORY_MODES.items():
        train = {block: features[block] for block in keys}
        memory = SoftEnvironmentSubspace.fit(slice_blocks(train, blocks["fit"]), teacher[blocks["fit"]],
                                             config, projection=projection, device=device)
        if name == "M3" and len(blocks["calibration"]) and not opts.disable_support_calibration:
            memory.calibrate(slice_blocks(train, blocks["calibration"]), teacher[blocks["calibration"]], config)
        memories[name] = memory.state
    return memories


def infer_routes(memories, features, router_q, opts):
    routes = {"M0": {"relative": router_q, "weight": router_q, "support": np.ones_like(router_q)}}
    for variant in MEMORY_MODES:
        routes[variant] = {name: value.cpu().numpy() for name, value in memories[variant].match(features).items()}
    routes["M4"] = {name: value.cpu().numpy() for name, value in memories["M3"].match(
        features, use_support=not opts.disable_support_calibration).items()}
    fused = fuse_routes(router_q, routes["M4"]["weight"], opts.memory_fraction)
    mass = fused.sum(1, keepdims=True)
    relative = np.divide(fused, mass, out=fuse_routes(router_q, routes["M3"]["relative"], opts.memory_fraction), where=mass>0)
    routes["Fusion"] = {"relative": relative, "weight": fused, "remaining_quality": (1.-mass[:, 0]).clip(0, 1)}
    return routes


def _summary_rows(routes, blocks, q_teacher, opts, support_available):
    reports = []
    parts = {f"train_{key}": ("train", positions, q_teacher[positions], "EIIL_TRAIN")
             for key, positions in blocks.items() if len(positions)}
    parts["train_all"] = ("train", np.arange(len(q_teacher)), q_teacher, "EIIL_TRAIN")
    for split in ("val", "test"):
        q = routes[split]["M0"]["relative"]
        parts[split] = (split, np.arange(len(q)), q, "original_Router_proxy")
    for name, (split, indices, labels, reference) in parts.items():
        for variant, route in routes[split].items():
            relative, weights = route["relative"][indices], route["weight"][indices]
            stats = agreement(labels, relative)
            mass = weights.sum(1)
            rows_have_support = support_available and variant in ("M4", "Fusion")
            reports.append(dict(split=name, variant=variant, reference=reference, **stats,
                                q_weight_mae=float(np.abs(labels-weights).mean()), mean_match_mass=float(mass.mean()),
                                known_retention=float((mass >= opts.support_threshold).mean()) if rows_have_support and name=="train_heldout" else None))
    return reports


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def _load_point(registry, key, a0, meta, opts, backbone):
    from tools.fpem_full_model_f03 import load_full_f03

    point, dependencies = None, {}
    run = opts.matching_r3_run or opts.matching_anchor_run
    if run:
        kind = opts.matching_r3_variant if opts.matching_r3_run else "F03"
        reference = registry.resolve_variant(key, run, kind, a0_sha256=a0.sha256, require_ready=True)
        point = load_trusted_checkpoint(reference.checkpoint)
        provenance = point.get("provenance", {})
        if (point.get("schema") != SCHEMA or point.get("variant") != kind or point.get("A0_sha256") != a0.sha256
                or provenance.get("router_sha256") != meta["router_sha256"]
                or provenance.get("teacher_sha256") != meta["q_sha256"]):
            raise ValueError("point checkpoint and matching use different EIIL assignments or Router weights")
        dependencies["Point"] = reference.checkpoint
    anchor = backbone
    if point and point["variant"] != "R3":
        anchor = load_full_f03(backbone, point["components"]["full_model"])
    return anchor, point, dependencies


@torch.no_grad()
def _point_fit_record(anchor, dataset, ids, args, device):
    from tools.run_fpem_dppm_g1_r3_full import history_key

    values = {"key": [], "y": [], "anchor": []}
    for history, target, marks, _ in _ordered_loader(dataset, ids, args):
        history = history.float().to(device)
        target = target[:, -args.pred_len:].float().to(device)
        prediction = anchor(history, marks.float().to(device))
        shift = history.mean(1, keepdim=True)
        key = history_key(history, 64).reshape(-1, 64)
        for name, value in (("key", key), ("y", (target-shift).transpose(1, 2).reshape(-1, args.pred_len)),
                            ("anchor", (prediction-shift).transpose(1, 2).reshape(-1, args.pred_len))):
            values[name].append(value.cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in values.items()}


@torch.no_grad()
def _point_scores(anchor, r3, weighting, dataset, ids, args, device, routes):
    from models.predictive_env.eiil3_linear_correction import correction_design
    from tools.run_fpem_dppm_g1_r3_full import history_key

    evaluators = {name: ForecastMetricAccumulator() for name in ("Anchor", *routes)}
    offset = 0
    for history, target, marks, _ in _ordered_loader(dataset, ids, args):
        history = history.float().to(device)
        point = anchor(history, marks.float().to(device))
        truth = target[:, -args.pred_len:].float().numpy()
        evaluators["Anchor"].update(point.cpu().numpy(), truth)
        if r3 is not None:
            centered = (point-history.mean(1, keepdim=True)).transpose(1, 2).reshape(-1, args.pred_len)
            key = history_key(history, 64).reshape(-1, 64)
            design = torch.from_numpy(correction_design(centered.cpu().numpy(), key.cpu().numpy())).to(device)
            empty = design.new_zeros((len(design), len(r3.experts)))
            experts = r3(design, empty)[0].reshape(len(history), args.enc_in, -1, args.pred_len)
        for name, route in routes.items():
            prediction = point
            if r3 is not None:
                weight = torch.as_tensor(route["weight"][offset:offset+len(history)], device=device, dtype=point.dtype)
                correction = torch.einsum("bk,bckt->btc", r3_route_weights(weight, weighting), experts)
                prediction = point+correction
            evaluators[name].update(prediction.cpu().numpy(), truth)
        offset += len(history)
    if offset != len(ids):
        raise ValueError("point evaluation dropped windows")
    return {name: {k: evaluator.result()[k] for k in ("mse", "mae")} for name, evaluator in evaluators.items()}


class FlowRouteReplay:
    """Supply alternate route weights to the existing frozen test sampler."""
    def __init__(self, split, route, weighting):
        self.split, self.route, self.weighting = split, route, weighting
        self.size = split.size
        if len(route) != self.size:
            raise ValueError("Flow arrays must align with matching windows")

    def batches(self, batch_size, device):
        offset = 0
        for batch in self.split.batches(batch_size, device):
            router = batch["q"] if batch["q"].ndim == 2 else batch["q"][:, 0]
            route = torch.as_tensor(self.route[offset:offset+len(router)], dtype=router.dtype, device=device)
            weights = r3_route_weights(route, self.weighting)
            batch["point"] = batch["invariant"]+torch.einsum("bk,bckt->btc", weights, batch["experts"])
            # The current Flow has only the known categorical components. Its
            # residual distribution uses the original Router for unresolved mass.
            batch["q"] = route+(1-route.sum(1, keepdim=True)).clamp_min(0)*router
            offset += len(router)
            yield batch


def _flow_scores(opts, a0_sha, router_sha, weighting, routes, sample_starts, cli, device):
    from tools.fpem_flow_evaluation import evaluate_gaussian_prior_batches
    from tools.run_fpem_soft_environment_flow import (load_exports, load_checkpoint, model_from_config,
                                                     sample_level_q, verify_gaussian_prior_checkpoint)

    family = "environment_gaussian_prior"
    splits, _, provenance = load_exports(opts.matching_flow_exports, require_full_test=True, family=family)
    test = splits["test"]
    components = test.metadata["folds"][0]["components"]
    if (components["A0"]["sha256"] != a0_sha or components["router"]["sha256"] != router_sha
            or provenance["manifest"]["prediction_units"] != "dataset_standardized"
            or not np.array_equal(test.arrays["sample_start"], sample_starts)
            or not np.allclose(sample_level_q(test.arrays["q"]), routes["M0"]["relative"], atol=1e-5)):
        raise ValueError("Flow export identity, scale, Router or TEST origins differ from the matcher")
    checkpoint = load_checkpoint(opts.matching_flow_checkpoint)
    if checkpoint.get("kind") != "environment_gaussian_prior_flow" or checkpoint.get("source_fingerprint") != provenance["source_fingerprint"]:
        raise ValueError("Flow checkpoint was fitted with a different export or family")
    verify_gaussian_prior_checkpoint(checkpoint, provenance, checkpoint["prior_metadata"]["variance_floor"])
    model = model_from_config(family, checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    # Verify the supplied R3 weighting against the stored original point.
    original = FlowRouteReplay(test, routes["M0"]["weight"], weighting)
    position = 0
    for batch in original.batches(opts.matching_flow_batch_size, device):
        actual = batch["point"].cpu().numpy()
        if not np.allclose(actual, test.arrays["point"][position:position+len(actual)], atol=2e-4, rtol=1e-5):
            raise ValueError("the exported point forecast uses different R3 weights")
        position += len(actual)
    inference = checkpoint["inference"]
    return {name: evaluate_gaussian_prior_batches(model, FlowRouteReplay(test, route["weight"], weighting), device,
             opts.matching_flow_batch_size, 100, inference["chunk_size"], inference["steps"], cli.seed+603, test=True)
            for name, route in routes.items()}


def run(cli, opts):
    from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection

    torch.set_num_threads(opts.matching_threads)
    if cli.gpu >= 0 and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(f"cuda:{cli.gpu}" if cli.gpu >= 0 else "cpu")
    registry = ArtifactRegistry(cli.registry)
    key = ArtifactKey(cli.backbone, cli.dataset, cli.pred_len, cli.exog, cli.seed)
    a0, backbone, args = a0_for_run(cli, registry, key, device)
    destination = registry.variant_dir(key, cli.run_id, VARIANT)
    if destination.exists():
        artifact = registry.resolve_variant(key, cli.run_id, VARIANT, a0_sha256=a0.sha256, require_ready=True)
        if not (destination/"complete.json").is_file():
            raise ValueError(f"incomplete matcher artifact {destination}")
        print("Existing complete matcher", artifact.checkpoint, flush=True)
        return artifact
    train, full_ids, router_payload, meta = environment_for_dataset(cli, registry, key, a0, backbone, args,
                                                                     device, reuse_only=True)
    folder = Path(meta["artifact_dir"])
    with np.load(folder/"assignments_train.npz", allow_pickle=False) as assignments:
        if not np.array_equal(assignments["sample_id"], full_ids):
            raise ValueError("the exact original EIIL sample IDs are required")
        teacher = assignments["q"][::opts.match_stride]
    router = load_history_router(router_payload)
    datasets = {"train": train}
    ids = {"train": full_ids[::opts.match_stride]}
    span = int(args.seq_len)+int(args.pred_len)
    blocks = purged_training_blocks(ids["train"], span)
    if opts.disable_support_calibration:
        blocks["calibration"] = np.empty(0, dtype=int)
    for split in ("val", "test"):
        base, datasets[split], _ = datasets_and_loaders(args, split)
        ids[split] = np.arange(0, len(base), opts.match_stride, dtype=np.int64)
    config = SubspaceConfig(opts.pca_dim, opts.pca_explained_variance, opts.fisher_dim, opts.fisher_ridge,
                            opts.covariance_shrinkage, opts.covariance_floor, opts.matching_temperature,
                            opts.support_knots, opts.min_calibration_effective)
    features, summaries, relative_router = {}, {}, {}
    for split in ("train", "val", "test"):
        print(f"Extracting {key.dataset} {split}: {len(ids[split])} history windows", flush=True)
        features[split], summaries[split], relative_router[split] = extract_histories(
            backbone, datasets[split], ids[split], args, device, router)
    states = _fit_memories(features["train"], teacher, blocks, config, opts, device)
    fit = blocks["fit"]
    fit_router, _ = fit_history_router(summaries["train"][fit], teacher[fit],
                                         summarized_channels=args.enc_in, **_router_settings(cli))
    loeo, samples = leave_one_environment_out(features["train"], teacher, blocks, config,
                        cutoff=opts.loeo_affiliation, threshold=opts.support_threshold, device=device)
    anchor, point_bundle, deps = _load_point(registry, key, a0, meta, opts, backbone)
    deps["Router"] = folder/"router.pt"
    support_available = len(states["M3"].get("calibration", ())) == router.env_num and all(
        value["available"] for value in states["M3"]["calibration"])
    default = {"router": "M0", "memory": "M3", "fusion": "Fusion"}[opts.matching_mode]
    audit = {"A0_sha256": a0.sha256, "EIIL_assignments_sha256": meta["q_sha256"],
             "router_sha256": meta["router_sha256"], "environment_artifact": str(folder), "default_variant": default,
             "feature_source": {"endogenous": "frozen A0 core.encode(history), pooled token mean/std",
                 "exogenous": f"historical encoder marks ({args.periodic_mode if args.exog_enabled else 'native TSLib timeF'}); five statistics per field",
                 "future_exogenous_used": False, "dimensions": {name: len(value[0]) for name, value in features["train"].items()}},
             "scalers_and_projections_fit_split": "early TRAIN block", "window_span": span,
             "blocks": {name: {"rows": len(part), "first_start": int(ids["train"][part[0]]) if len(part) else None,
                                "last_end_exclusive": int(ids["train"][part[-1]])+span if len(part) else None} for name, part in blocks.items()},
             "teacher_uses_full_TRAIN": True, "archived_router_fitted_on_full_TRAIN": True,
             "test_q_reference": "Router agreement proxy; no EIIL label in VAL or TEST", "support_available": support_available,
             "prediction_units": "dataset_standardized", "evaluation_stride": opts.match_stride,
             "config": asdict(config), "options": vars(opts)}

    def write_artifact(path):
        out = path.parent
        torch.save({"schema": "fpem_environment_matching_v1", "A0_sha256": a0.sha256, "memories": states,
                    "router_sha256": meta["router_sha256"], "teacher_sha256": meta["q_sha256"],
                    "key": asdict(key), "default_variant": default, "memory_fraction": opts.memory_fraction}, path)
        reloaded = load_trusted_checkpoint(path)
        memories = {name: SoftEnvironmentSubspace(state, device) for name, state in reloaded["memories"].items()}
        routes = {}
        for split, values in features.items():
            routes[split] = infer_routes(memories, values, relative_router[split], opts)
            if split == "train":
                with torch.no_grad():
                    fit_q = fit_router.network(torch.from_numpy(summaries[split])).softmax(-1).numpy()
                routes[split]["M0_fit_only"] = {"relative": fit_q, "weight": fit_q}
                prior = np.broadcast_to(teacher[fit].mean(0), teacher.shape)
                routes[split]["TrainPrior"] = {"relative": prior, "weight": prior}
            arrays = {"sample_id": ids[split]}
            for name, result in routes[split].items():
                for field in ("relative", "weight", "support", "distance", "remaining_quality"):
                    if field in result:
                        arrays[f"{name}_{field}"] = result[field].astype(np.float32)
            arrays["q_router"] = relative_router[split]
            arrays["q_memory"] = routes[split]["M3"]["weight"].astype(np.float32)
            arrays["q_memory_supported"] = routes[split]["M4"]["weight"].astype(np.float32)
            arrays["selected_q"] = routes[split][default]["weight"].astype(np.float32)
            if split == "train":
                arrays["q_teacher"] = teacher
                for name, part in blocks.items():
                    arrays[f"{name}_row"] = part
            np.savez_compressed(out/f"routes_{split}.npz", **arrays)
        rows = _summary_rows(routes, blocks, teacher, opts, support_available)
        _write_csv(out/"matching_metrics.csv", rows)
        _write_csv(out/"leave_one_environment_out.csv", loeo)
        np.savez_compressed(out/"leave_one_environment_out.npz", **{
            f"env_{e}_{name}": ids["train"][array] if name=="row" else array
            for e, values in samples.items() for name, array in values.items()})
        views = {"TSLib VAL (Router proxy)": {**routes["val"]["M3"], "q": relative_router["val"]}}
        heldout = blocks["heldout"]
        if len(heldout):
            views["Purged TRAIN holdout (EIIL q)"] = {**{col: routes["train"]["M3"][col][heldout]
                for col in ("pca", "projection", "distance")}, "q": teacher[heldout]}
        make_plots(out, views, rows, samples)
        r3_state = point_bundle["components"].get("r3") if point_bundle else None
        predictions = []
        weighting = point_bundle.get("r3_weighting", cli.r3_weighting) if point_bundle else cli.r3_weighting
        if opts.fit_r3_control:
            print("Fitting one original-Router R3 control with the frozen forecast anchor", flush=True)
            rec = {name: _point_fit_record(anchor, datasets[split], ids[split], args, device)
                   for name, split in (("A", "train"), ("val", "val"))}
            fit_cli = SimpleNamespace(**vars(cli)); fit_cli.selection_split = "val"
            r3_state, selection = _fit_entropy_r3(fit_cli, rec, {"A": relative_router["train"], "val": relative_router["val"]},
                {name: part["anchor"] for name, part in rec.items()}, args.enc_in, out/"r3_control")
            torch.save({"state_dict": r3_state, "A0_sha256": a0.sha256, "router_sha256": meta["router_sha256"],
                        "weighting": weighting, "selection": selection}, out/"r3_control"/"selected.pt")
            del rec
        r3 = None
        if r3_state is not None:
            shape = r3_state["experts.0.weight"].shape
            r3 = EnvironmentLinearCorrection(shape[1], shape[0], router.env_num).to(device)
            r3.load_state_dict(r3_state, strict=True)
            r3.eval().requires_grad_(False)
        point_source = "frozen_F03" if opts.matching_anchor_run or (point_bundle and point_bundle["variant"] != "R3") else "frozen_A0"
        for split in ("val", "test"):
            scores = _point_scores(anchor, r3, weighting, datasets[split], ids[split], args, device, routes[split])
            predictions.extend({"variant": name, "split": split, **scores[name], "crps": None, "rows": len(ids[split]),
                               "source": point_source+"_with_R3" if r3 is not None else point_source+"_anchor_only"}
                               for name in scores)
        if opts.matching_flow_exports:
            import pandas as pd
            from models.predictive_env.periodic_exog import _split_bounds
            dates = pd.read_csv(Path(args.root_path)/args.data_path, usecols=["date"])
            start, _ = _split_bounds(key.dataset, "test", len(dates), args.seq_len)
            flow = _flow_scores(opts, a0.sha256, meta["router_sha256"], weighting, routes["test"],
                                ids["test"]+start+args.seq_len, cli, device)
            predictions.extend({"variant": name, "split": "test", "mse": s["point_MSE"], "mae": s["point_MAE"],
                               "crps": s["CRPS"], "rows": s["rows"], "source": "frozen_Gaussian_prior_Flow"}
                               for name, s in flow.items())
            write_json(out/"flow_scores.json", flow)
        _write_csv(out/"forecast_metrics.csv", predictions)
        audit["has_r3"] = r3 is not None
        audit["crps_status"] = "frozen Flow replay" if opts.matching_flow_exports else "missing a matching frozen Flow checkpoint and whole-system OOF export"
        write_json(out/"metrics.json", {**audit, "matching": rows, "forecast": predictions, "loeo": loeo,
            "memory_diagnostics": {name: {k: v for k, v in state.items() if k not in
                ("scalers", "center", "pca", "fisher", "mean", "covariance", "support_tables")} for name, state in states.items()}})
        brief = {s["variant"]: s["q_mae"] for s in rows if s["split"] == "train_heldout"}
        print("Purged TRAIN soft q MAE", brief, flush=True)
    result = registry.publish_variant(key, cli.run_id, VARIANT, write_artifact, a0_checkpoint=a0.checkpoint,
        a0_sha256=a0.sha256, dependencies=deps, inference_ready=True, materialize_dependencies=False,
        extra={"environment_artifact": str(folder), "teacher_sha256": meta["q_sha256"],
               "router_sha256": meta["router_sha256"], "metric_space": "dataset_standardized"})
    print("Complete environment matching:", result.checkpoint.parent, flush=True)
    return result


def main(argv=None):
    cli, opts = parse_args(argv)
    run(cli, opts)


if __name__ == "__main__":
    main()
