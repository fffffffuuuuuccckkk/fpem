"""Purged TRAIN validation and visualization for soft environment matching."""
from __future__ import annotations

import numpy as np

from models.predictive_env.soft_environment_subspace import SoftEnvironmentSubspace


def purged_training_blocks(sample_ids, span):
    """An origin covers [sample_id, sample_id + seq_len + pred_len)."""
    ids = np.asarray(sample_ids, dtype=np.int64)
    if ids.ndim != 1 or len(ids) < 2 or np.any(np.diff(ids) <= 0) or span < 1:
        raise ValueError("ordered unique TRAIN window starts and a positive span are required")
    usable = int(ids[-1] - ids[0] + span - 3*(span-1))
    empty = np.empty(0, dtype=np.int64)
    if usable >= 3:
        first = int(ids[0] + span-1 + max(1, int(.6*usable)))
        second = first + span-1 + max(1, int(.2*usable))
        fit = np.flatnonzero(ids+span <= first)
        calibration = np.flatnonzero((ids >= first) & (ids+span <= second))
        check = np.flatnonzero(ids >= second)
        if len(fit) >= 2 and len(calibration) and len(check):
            assert ids[fit[-1]]+span <= ids[calibration[0]] and ids[calibration[-1]]+span <= ids[check[0]]
            return {"fit": fit, "calibration": calibration, "heldout": check}
    # Short TRAIN splits can still evaluate relative matching with two disjoint blocks.
    boundary = int(ids[0] + .7*(ids[-1]+span-ids[0]))
    fit, check = np.flatnonzero(ids+span <= boundary), np.flatnonzero(ids >= boundary)
    if len(fit) >= 2 and len(check):
        return {"fit": fit, "calibration": empty, "heldout": check}
    return {"fit": np.arange(len(ids)), "calibration": empty, "heldout": empty}


def slice_blocks(features, indices):
    return {name: values[indices] for name, values in features.items()}


def agreement(teacher, predicted):
    """Compare normalized probabilities; use argmax only for reported agreement."""
    teacher = np.asarray(teacher, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if teacher.shape != predicted.shape or teacher.ndim != 2 or not len(teacher):
        raise ValueError("aligned soft [N,K] arrays are required for agreement")
    middle = (teacher+predicted)/2
    def kl(x, y):
        return np.sum(x*(np.log(x.clip(1e-12))-np.log(y.clip(1e-12))), axis=1)
    confusion = teacher.T @ predicted
    confusion /= confusion.sum(1, keepdims=True).clip(1e-12)
    return {"rows": len(teacher), "q_mae": float(np.abs(teacher-predicted).mean()),
            "q_rmse": float(np.sqrt(np.square(teacher-predicted).mean())),
            "q_kl": float(kl(teacher, predicted).mean()),
            "q_js": float((kl(teacher, middle)+kl(predicted, middle)).mean()/2),
            "top1_agreement": float((teacher.argmax(1)==predicted.argmax(1)).mean()),
            "soft_confusion": confusion.tolist()}


def leave_one_environment_out(features, teacher, blocks, config, *, cutoff, threshold, device):
    """Omit high affiliation to one environment and evaluate temporally held-out windows."""
    from sklearn.metrics import roc_auc_score

    reports, samples = [], {}
    for omitted in range(teacher.shape[1]):
        keep = np.arange(teacher.shape[1]) != omitted
        fit, calibration, check = (blocks[name] for name in ("fit", "calibration", "heldout"))
        fit = fit[teacher[fit, omitted] <= 1-cutoff]
        calibration = calibration[teacher[calibration, omitted] <= 1-cutoff]
        known = check[teacher[check, omitted] <= 1-cutoff]
        unseen = check[teacher[check, omitted] >= cutoff]
        report = {"omitted_environment": omitted, "fit_rows": len(fit), "calibration_rows": len(calibration),
                  "known_rows": len(known), "omitted_rows": len(unseen), "affiliation_cutoff": cutoff,
                  "support_threshold": threshold}
        if min(len(fit), len(calibration), len(known), len(unseen)) < 2:
            report["reason"] = "insufficient purged TRAIN windows with the specified soft affiliation"
            reports.append(report)
            continue
        def conditional(indices):
            labels = teacher[indices][:, keep]
            return labels/labels.sum(1, keepdims=True)
        projection = "pca" if keep.sum() == 1 else "fisher"
        memory = SoftEnvironmentSubspace.fit(slice_blocks(features, fit), conditional(fit), config,
                                             projection=projection, device=device)
        if not memory.rank and projection == "fisher":
            projection = "pca"
            memory = SoftEnvironmentSubspace.fit(slice_blocks(features, fit), conditional(fit), config,
                                                 projection=projection, device=device)
        memory.calibrate(slice_blocks(features, calibration), conditional(calibration), config)
        report.update(projection=projection, rank=memory.rank, calibration=memory.state["calibration"])
        if not all(entry["available"] for entry in memory.state["calibration"]):
            report["reason"] = "insufficient calibrated support in the retained environments"
            reports.append(report)
            continue
        indices = np.r_[known, unseen]
        result = memory.match(slice_blocks(features, indices), use_support=True)
        mass = result["weight"].sum(1).cpu().numpy()
        is_omitted = np.arange(len(indices)) >= len(known)
        report.update(known_retention=float((mass[~is_omitted] >= threshold).mean()),
                      omitted_rejection=float((mass[is_omitted] < threshold).mean()),
                      auroc=float(roc_auc_score(is_omitted, 1.-mass)))
        reports.append(report)
        samples[omitted] = {"row": indices, "mass": mass, "omitted": is_omitted}
    return reports, samples


def make_plots(output, views, matching_rows, loeo, *, max_points=4000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10")
    available = [(label, view) for label, view in views.items() if len(view["q"])]
    fig, axes = plt.subplots(len(available), 3, figsize=(11, 3*len(available)), squeeze=False,
                             constrained_layout=True)
    for (label, view), (pca_ax, fisher_ax, distance_ax) in zip(available, axes):
        pca, projection, distance, q = (view[key] for key in ("pca", "projection", "distance", "q"))
        axis_rows = np.linspace(0, len(q)-1, min(len(q), max_points), dtype=int)
        if pca.shape[1]:
            palette = np.asarray([colors(e)[:3] for e in range(q.shape[1])])
            y = pca[axis_rows, 1] if pca.shape[1] > 1 else np.zeros(len(axis_rows))
            pca_ax.scatter(pca[axis_rows, 0], y, c=np.clip(q[axis_rows] @ palette, 0., 1.), s=8, alpha=.35)
            pca_ax.set(xlabel="PC 1", ylabel="PC 2" if pca.shape[1] > 1 else "")
        else:
            pca_ax.text(.5, .5, "Zero PCA rank", ha="center", transform=pca_ax.transAxes)
        for label_index in range(q.shape[1]):
            if projection.shape[1]:
                fisher_ax.hist(projection[:, 0], bins=35, weights=q[:, label_index], histtype="step",
                               color=colors(label_index), label=f"Env {label_index+1}")
            distance_ax.hist(distance[:, label_index], bins=35, weights=q[:, label_index], histtype="step",
                             color=colors(label_index), label=f"Env {label_index+1}")
        if not projection.shape[1]:
            fisher_ax.text(.5, .5, "Zero Fisher rank", ha="center", transform=fisher_ax.transAxes)
        pca_ax.set_title(f"{label} · PCA")
        fisher_ax.set(title=f"{label} · Fisher", xlabel="First Fisher coordinate")
        distance_ax.set(title=f"{label} · Distance", xlabel="Squared Mahalanobis distance")
        distance_ax.legend(frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"environment_projection.{suffix}", dpi=180)
    plt.close(fig)

    holdout = {r["variant"]: r for r in matching_rows if r["split"] == "train_heldout"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), constrained_layout=True)
    methods = [m for m in ("M0", "M0_fit_only", "M1", "M2", "M3", "M4", "M5", "Fusion") if m in holdout]
    if methods:
        axes[0].bar(methods, [holdout[m]["q_mae"] for m in methods], color="#4477aa")
        axes[0].tick_params(axis="x", labelrotation=35)
        axes[0].set(ylabel="MAE to EIIL q", title="Purged TRAIN holdout")
        image = axes[1].imshow(holdout["M3"]["soft_confusion"], vmin=0, vmax=1, cmap="Blues")
        fig.colorbar(image, ax=axes[1])
        axes[1].set(xlabel="Matched environment", ylabel="EIIL reference environment", title="M3 soft confusion")
    else:
        for ax in axes:
            ax.text(.5, .5, "No independent TRAIN holdout", ha="center", transform=ax.transAxes)
    fig.savefig(output/"matching_ablation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.3), constrained_layout=True)
    for env, values in loeo.items():
        for name, mask, linestyle in (("retained", ~values["omitted"], "-"), ("held out", values["omitted"], "--")):
            hist, edges = np.histogram(values["mass"][mask], bins=np.linspace(0, 1, 26), density=True)
            ax.step(edges[:-1], hist, where="post", color=colors(env), ls=linestyle, label=f"Env {env+1} {name}")
    if loeo:
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(.5, .5, "Insufficient held-out environment support", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Total supported match mass", ylabel="Density", title="Leave-one-environment-out")
    fig.savefig(output/"support_holdout.png", dpi=180)
    plt.close(fig)
