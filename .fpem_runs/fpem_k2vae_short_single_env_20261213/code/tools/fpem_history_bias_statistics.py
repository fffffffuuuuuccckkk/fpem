"""Leakage-safe probes and time-block inference for the frozen-A0 bias study."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import linalg
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    auc, balanced_accuracy_score, mean_absolute_error, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler


SPLITS = ("train", "val", "test")
CORE = {
    "A": (), "B": ("time",), "C": ("output",), "D": ("stats",), "E": ("hidden",),
    "F": ("hidden", "exog"), "G": ("hidden", "output"),
}
COMPARISONS = (
    ("E", "A"), ("E", "B"), ("E", "D"), ("E", "C"), ("G", "C"),
    ("F", "E"), ("X", "B"), ("All", "All-no-hidden"),
    ("All", "All-no-stats"), ("All", "All-no-exog"),
)


def bounds(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return tuple(np.quantile(values, [.025, .975])) if len(values) else (np.nan, np.nan)


def fdr(pvalues):
    """Benjamini–Hochberg with missing tests excluded from the family."""
    values = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(values), np.nan)
    order = np.flatnonzero(np.isfinite(values))
    order = order[np.argsort(values[order])]
    m = len(order)
    if m:
        adjusted[order] = np.minimum.accumulate((values[order] * m / np.arange(1, m + 1))[::-1])[::-1].clip(0., 1.)
    return adjusted


def feature_design(records, names, opts):
    features = {split: {} for split in SPLITS}
    labels, provenance = {}, {}
    for group in ("time", "output", "stats", "hidden", "exog"):
        train = records["train"][group]
        if not train.shape[1]:
            continue
        keep = train.std(0, dtype=np.float64) > 1e-9
        if not keep.any():
            continue
        scaler = StandardScaler().fit(train[:, keep])
        transformed = {split: scaler.transform(records[split][group][:, keep]) for split in SPLITS}
        group_names = list(np.asarray(names[group])[keep])
        cap = {"output": opts.output_dim, "hidden": opts.hidden_dim}.get(group)
        rank = min(cap, len(group_names), len(train) - 1) if cap else None
        explained = None
        if rank and rank < len(group_names):
            pca = PCA(n_components=rank, svd_solver="randomized", random_state=opts.seed)
            pca.fit(transformed["train"])
            transformed = {split: pca.transform(x) for split, x in transformed.items()}
            projected_scale = StandardScaler().fit(transformed["train"])
            transformed = {split: projected_scale.transform(x) for split, x in transformed.items()}
            explained = pca.explained_variance_ratio_.tolist()
            group_names = [f"{group}_pc{i + 1:02d}" for i in range(rank)]
        for split in SPLITS:
            features[split][group] = np.ascontiguousarray(transformed[split], dtype=np.float32)
        labels[group] = group_names
        provenance[group] = {"input": names[group], "used": group_names, "scope": "TRAIN",
                             "pca_explained_variance_ratio": explained}
    return features, labels, provenance


def designs(features):
    present = tuple(features["train"])
    groups = {k: v for k, v in CORE.items() if all(g in present for g in v)}
    if "exog" in present:
        groups["X"] = ("exog",)
    groups["All"] = present
    for key in ("hidden", "stats", "exog"):
        if key in present:
            groups[f"All-no-{key}"] = tuple(g for g in present if g != key)
    return groups, {
        split: {
            group: np.column_stack([features[split][key] for key in columns])
            for group, columns in groups.items() if columns
        } for split in SPLITS
    }


@dataclass
class Model:
    group: str
    family: str
    regression: object
    classifier: object
    bias_mean: float
    bias_scale: float
    sign_prior: float
    threshold: float
    reg_alpha: float | None
    cls_alpha: float | None
    val_mae: float
    val_auc: float

    def predict(self, x, size):
        reg = (np.full(size, self.bias_mean) if self.regression is None
               else self.bias_scale * self.regression.predict(x) + self.bias_mean)
        cls = (np.full(size, self.sign_prior) if self.classifier is None
               else self.classifier.predict_proba(x)[:, 1])
        return reg, cls


def safe_auc(s, p):
    return float(roc_auc_score(s, p)) if len(np.unique(s)) == 2 else np.nan


def _threshold(s, p, neutral):
    if len(np.unique(s[neutral])) != 2:
        return .5
    fpr, tpr, cut = roc_curve(s[neutral], p[neutral], drop_intermediate=False)
    valid = np.flatnonzero(np.isfinite(cut))
    best = valid[np.isclose((tpr - fpr)[valid], (tpr - fpr)[valid].max())]
    return float(cut[best[np.argmin(abs(cut[best] - .5))]])


def fit_probes(groups, x_train, x_val, y_train, y_val, opts):
    """This function cannot access TEST labels or features."""
    mean = float(y_train.mean())
    scale = max(float(y_train.std()), 1e-12)
    z = ((y_train - mean) / scale).astype(np.float32)
    yt, yv = y_train > 0, y_val > 0
    mt, mv = abs(y_train) > opts.neutral, abs(y_val) > opts.neutral
    prior = float(yt[mt].mean()) if mt.any() else .5
    config = {"hidden_layer_sizes": (opts.mlp_width,), "max_iter": opts.mlp_epochs,
              "batch_size": 256, "random_state": opts.seed}
    models, search = {}, []
    for group in groups:
        if group == "A":
            model = Model(group, "constant", None, None, mean, scale, prior, .5, None, None,
                          float(np.abs(y_val - mean).mean()), safe_auc(yv[mv], np.full(mv.sum(), prior)))
            models[group, "constant"] = model
            continue
        x, v = x_train[group], x_val[group]
        families = ("linear", "mlp") if group in CORE or group == "X" else ("linear",)
        print(f"Fitting history probes {group} ({x.shape[1]} inputs)", flush=True)
        for family in families:
            reg_choice, cls_choice = (np.inf, None, None), (-np.inf, None, None)
            alphas = opts.ridge_alphas if family == "linear" else opts.mlp_alphas
            for alpha in alphas:
                reg = Ridge(alpha=alpha) if family == "linear" else MLPRegressor(alpha=alpha, **config)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    reg.fit(x, z)
                    mae = float(mean_absolute_error(y_val, scale * reg.predict(v) + mean))
                    score = np.nan
                    cls = None
                    if len(np.unique(yt[mt])) == 2:
                        cls = (LogisticRegression(C=1 / alpha, max_iter=250)
                               if family == "linear" else MLPClassifier(alpha=alpha, **config))
                        cls.fit(x[mt], yt[mt])
                        score = safe_auc(yv[mv], cls.predict_proba(v[mv])[:, 1]) if mv.any() else np.nan
                search.append({"group": group, "family": family, "alpha": alpha,
                               "val_mae": mae, "val_auc": score})
                if mae < reg_choice[0]:
                    reg_choice = mae, alpha, reg
                if cls is not None and (cls_choice[2] is None or score > cls_choice[0]):
                    cls_choice = score, alpha, cls
            mae, ar, reg = reg_choice
            score, ac, cls = cls_choice
            prob = cls.predict_proba(v)[:, 1] if cls is not None else np.full(len(v), prior)
            cut = _threshold(yv, prob, mv) if cls is not None else .5
            models[group, family] = Model(group, family, reg, cls, mean, scale, prior, cut, ar, ac,
                                          mae, score if cls is not None else safe_auc(yv[mv], prob[mv]))
    chosen_reg, chosen_cls = {}, {}
    for group in groups:
        members = [model for model in models.values() if model.group == group]
        chosen_reg[group] = min(members, key=lambda m: m.val_mae).family
        chosen_cls[group] = max(members, key=lambda m: m.val_auc if np.isfinite(m.val_auc) else -np.inf).family
    return models, chosen_reg, chosen_cls, search


def reg_scores(y, p, mean):
    e = y - p
    mse = np.mean(e ** 2)
    mae = np.mean(abs(e))
    base = np.mean(abs(y - mean))
    variance = np.var(y)
    return {"r2": 1 - mse / variance if variance > 0 else np.nan, "mae": mae,
            "rmse": np.sqrt(mse), "mae_gain_vs_mean": 1 - mae / base if base > 0 else np.nan,
            "rmse_gain_vs_mean": 1 - np.sqrt(mse / np.mean((y - mean) ** 2)) if np.any(y != mean) else np.nan}


def cls_scores(y, p, cut, mask):
    s, prob = y[mask] > 0, p[mask]
    empty = {"auc": np.nan, "pr_auc": np.nan, "balanced_accuracy": np.nan,
             "f1": np.nan, "precision": np.nan, "recall": np.nan}
    row = {"classified_n": len(s), "underestimated_fraction": np.mean(s) if len(s) else np.nan, **empty}
    if len(np.unique(s)) < 2:
        return row
    precision_curve, recall_curve, _ = precision_recall_curve(s, prob)
    decision = prob >= cut
    prec, rec, f1, _ = precision_recall_fscore_support(s, decision, average="binary", zero_division=0)
    return dict(row, auc=roc_auc_score(s, prob), pr_auc=auc(recall_curve, precision_curve),
                balanced_accuracy=balanced_accuracy_score(s, decision), f1=f1, precision=prec, recall=rec)


class TimeBlocks:
    def __init__(self, ids, opts):
        if len(ids) > 1 and np.any(np.diff(ids) != opts.stride):
            raise ValueError("Block inference requires regularly spaced window origins")
        self.size = max(1, opts.block_length // opts.stride)
        self.blocks = [np.arange(i, min(len(ids), i + self.size)) for i in range(0, len(ids), self.size)]
        self.full = len(ids) // self.size
        self.usable = self.full >= opts.min_blocks
        self.length = len(ids)
        rng = np.random.default_rng(opts.seed + 1411)
        self.draws = (rng.integers(0, len(self.blocks), size=(opts.bootstrap, len(self.blocks)))
                      if self.usable else np.empty((0, len(self.blocks)), dtype=int))
        self.order = np.arange(self.full * self.size).reshape(self.full, self.size)
        strata_count = min(opts.time_blocks, max(1, self.full // 3))
        self.strata = np.array_split(np.arange(self.full), strata_count)

    def bootstrap(self):
        for choice in self.draws:
            yield np.concatenate([self.blocks[i] for i in choice])

    def permute(self, rng):
        """Shuffle equal contiguous blocks inside prespecified chronological strata."""
        perm = np.concatenate([rng.permutation(b) for b in self.strata])
        return self.order[perm].reshape(-1)


def score_intervals(y, p, prob, mean, neutral, blocks):
    r2, mae, aucs = [], [], []
    for ids in blocks.bootstrap():
        ys = y[ids]
        reg = reg_scores(ys, p[ids], mean)
        r2.append(reg["r2"])
        mae.append(reg["mae"])
        mask = abs(ys) > neutral
        aucs.append(safe_auc(ys[mask] > 0, prob[ids][mask]))
    return {k + suffix: value for k, values in (("r2", r2), ("mae", mae), ("auc", aucs))
            for suffix, value in zip(("_low", "_high"), bounds(values))}


def model_permutation(y, p, prob, neutral, blocks, opts):
    if not blocks.usable:
        return {"mae_perm_p": np.nan, "r2_perm_p": np.nan, "auc_perm_p": np.nan, "permutation_n": 0}
    n = blocks.order.size
    y0, p0, prob0 = y[:n], p[:n], prob[:n]
    mask = abs(y0) > neutral
    reference_mae = np.abs(y0 - p0).mean()
    reference_mse = np.square(y0 - p0).mean()
    reference_auc = safe_auc(y0[mask] > 0, prob0[mask])
    lim = np.zeros(3, dtype=int)
    rng = np.random.default_rng(opts.seed + 1001)
    for _ in range(opts.permutations):
        yy = y[blocks.permute(rng)]
        mask = abs(yy) > neutral
        lim += (np.abs(yy - p0).mean() <= reference_mae, np.square(yy - p0).mean() <= reference_mse,
                safe_auc(yy[mask] > 0, prob0[mask]) >= reference_auc)
    ps = (lim + 1) / (opts.permutations + 1)
    return {"mae_perm_p": ps[0], "r2_perm_p": ps[1],
            "auc_perm_p": ps[2] if np.isfinite(reference_auc) else np.nan, "permutation_n": n}


def score_models(models, chosen_reg, chosen_cls, x, records, blocks, intervals, opts):
    predictions, rows, time_rows, amplitude_rows = {}, [], [], []
    ytrain = records["train"]["bias"]
    nonneutral = abs(ytrain) > opts.neutral
    cuts = (np.unique(np.quantile(abs(ytrain[nonneutral]), [1 / 3, 2 / 3]))
            if nonneutral.any() else np.array([]))
    for kind, model in models.items():
        group, family = kind
        if group in CORE or group == "X":
            print(f"Evaluating {group}/{family}", flush=True)
        for split in ("val", "test"):
            y = records[split]["bias"]
            p, prob = model.predict(x[split].get(group), len(y))
            predictions[split, group, family] = p, prob
            tags = {"split": split, "group": group, "family": family, "windows": len(y),
                    "val_selected_reg": family == chosen_reg[group],
                    "val_selected_cls": family == chosen_cls[group], "ridge_or_mlp_alpha": model.reg_alpha,
                    "logistic_or_mlp_alpha": model.cls_alpha, "decision_threshold": model.threshold}
            row = dict(tags, **reg_scores(y, p, model.bias_mean),
                       **cls_scores(y, prob, model.threshold, abs(y) > opts.neutral))
            if split == "test":
                row.update(score_intervals(y, p, prob, model.bias_mean, opts.neutral, blocks))
                row.update(model_permutation(y, p, prob, opts.neutral, blocks, opts))
                tags = {"group": group, "family": family}
                for j, sel in enumerate(intervals):
                    time_rows.append(dict(tags, period=j + 1, windows=len(sel),
                        start_index=int(records["test"]["origin"][sel[0]]),
                        end_index=int(records["test"]["origin"][sel[-1]]),
                        **reg_scores(y[sel], p[sel], model.bias_mean),
                        **cls_scores(y[sel], prob[sel], model.threshold, abs(y[sel]) > opts.neutral)))
                band = np.searchsorted(cuts, abs(y), side="right")
                for j, (lo, hi) in enumerate(zip(np.r_[opts.neutral, cuts], np.r_[cuts, np.inf])):
                    mask = (band == j) & (abs(y) > opts.neutral)
                    amplitude_rows.append(dict(tags, band=j + 1, lower=lo, upper=hi,
                                                **cls_scores(y, prob, model.threshold, mask)))
            rows.append(row)
    test_rows = [row for row in rows if row["split"] == "test"]
    for metric in ("mae", "r2", "auc"):
        for row, q in zip(test_rows, fdr([row[f"{metric}_perm_p"] for row in test_rows])):
            row[f"{metric}_perm_fdr"] = q
    primary = [row for row in test_rows if row["group"] in ("D", "E") and row["val_selected_cls"]]
    for row, q in zip(primary, fdr([row["auc_perm_p"] for row in primary])):
        row["primary_direction_perm_fdr"] = q
    return predictions, rows, time_rows, amplitude_rows


def compare_models(predictions, selected_reg, selected_cls, y, blocks, opts):
    rows = []
    for other, base in COMPARISONS:
        if other not in selected_reg or base not in selected_reg:
            continue
        p1 = predictions["test", other, selected_reg[other]][0]
        p0 = predictions["test", base, selected_reg[base]][0]
        q1 = predictions["test", other, selected_cls[other]][1]
        q0 = predictions["test", base, selected_cls[base]][1]
        error_gain = abs(y - p0) - abs(y - p1)

        def auc_gain(sel):
            yy = y[sel]
            mask = abs(yy) > opts.neutral
            return safe_auc(yy[mask] > 0, q1[sel][mask]) - safe_auc(yy[mask] > 0, q0[sel][mask])

        m_ci, a_ci = [], []
        for sample in blocks.bootstrap():
            m_ci.append(error_gain[sample].mean())
            a_ci.append(auc_gain(sample))
        ml, mh = bounds(m_ci)
        al, ah = bounds(a_ci)
        rows.append({"candidate": other, "control": base, "mae_gain": error_gain.mean(),
                     "mae_gain_low": ml, "mae_gain_high": mh, "auc_gain": auc_gain(slice(None)),
                     "auc_gain_low": al, "auc_gain_high": ah})
    return rows


def quantile_analysis(records, features, names, blocks, intervals, opts):
    y = records["test"]["bias"]
    groups = [("stats", records["train"]["stats"], records["test"]["stats"], names["stats"])]
    if "hidden" in features["train"]:
        k = opts.deep_quantiles
        groups.append(("hidden", features["train"]["hidden"][:, :k], features["test"]["hidden"][:, :k],
                       names["hidden"][:k]))
    unit = np.arange(len(y)) // blocks.size
    rows = []
    for source, fit, data, column_names in groups:
        for j, name in enumerate(column_names):
            cut = np.unique(np.quantile(fit[:, j], np.linspace(0, 1, opts.quantile_bins + 1)[1:-1]))
            bins = np.searchsorted(cut, data[:, j], side="right")
            for bin_i, (lo, hi) in enumerate(zip(np.r_[-np.inf, cut], np.r_[cut, np.inf])):
                keep = bins == bin_i
                bc = np.bincount(unit[keep], minlength=len(blocks.blocks))
                bs = np.bincount(unit[keep], weights=y[keep], minlength=len(blocks.blocks))
                bottom, top = np.nan, np.nan
                if len(blocks.draws) and np.count_nonzero(bc) >= opts.min_blocks:
                    denom = bc[blocks.draws].sum(1)
                    good = denom > 0
                    bottom, top = bounds(bs[blocks.draws].sum(1)[good] / denom[good])
                for step, sel in enumerate((np.arange(len(y)), *intervals)):
                    values = y[sel[keep[sel]]]
                    rows.append({"feature": name, "source": source, "quantile_bin": bin_i + 1,
                        "time_period": step, "n": len(values), "supported_blocks": int(np.count_nonzero(bc)) if not step else
                        int(len(np.unique(unit[sel[keep[sel]]]))), "lower": lo, "upper": hi,
                        "bias_mean": values.mean() if len(values) else np.nan,
                        "bias_median": np.median(values) if len(values) else np.nan,
                        "under_fraction": (values > opts.neutral).mean() if len(values) else np.nan,
                        "over_fraction": (values < -opts.neutral).mean() if len(values) else np.nan,
                        "bias_low": bottom if not step else np.nan, "bias_high": top if not step else np.nan})
    return rows


def conditional_analysis(features, names, y, blocks, intervals, opts):
    components = []
    for group, columns in names.items():
        limit = opts.deep_quantiles if group == "hidden" else len(columns)
        components.extend((group, col, j) for j, col in enumerate(columns[:limit]))
    train = np.column_stack([np.ones(len(features["train"][components[0][0]])),
                            *[features["train"][g][:, j] for g, _, j in components]])
    test = np.column_stack([np.ones(len(y)), *[features["test"][g][:, j] for g, _, j in components]])
    # Fix the full-rank column set using TRAIN, including an explicit intercept.
    _, r, piv = linalg.qr(train[:, 1:], mode="economic", pivoting=True)
    rank = int((abs(np.diag(r)) > (max(1., abs(r[0, 0])) * 1e-6)).sum()) if len(r) else 0
    keep = [0, *sorted(piv[:rank] + 1)]
    design = test[:, keep]
    identified = np.linalg.matrix_rank(design) == len(keep)
    bread = np.linalg.pinv(design.T @ design, rcond=1e-12)
    beta = np.linalg.lstsq(design, y, rcond=1e-10)[0]
    lookup = {v: i for i, v in enumerate(keep)}
    se = np.full(len(keep), np.nan)
    df = len(blocks.blocks) - 1
    if blocks.usable and len(y) > len(keep) and identified:
        error = y - design @ beta
        influence = np.stack([design[where].T @ error[where] for where in blocks.blocks]) @ bread
        correction = (df + 1) / df * (len(y) - 1) / (len(y) - len(keep))
        se = np.sqrt(correction * np.square(influence).sum(0))
    critical = student_t.ppf(.975, df=df) if df > 0 else np.nan
    by_period = []
    for sel in intervals:
        period = design[sel]
        enough = len(sel) > len(keep) and np.linalg.matrix_rank(period) == len(keep)
        by_period.append(np.linalg.lstsq(period, y[sel], rcond=1e-10)[0] if enough else np.full(len(keep), np.nan))
    rows = []
    for i, (group, col, _) in enumerate(components, start=1):
        pos = lookup.get(i)
        coef, sem = (beta[pos], se[pos]) if pos is not None and identified else (np.nan, np.nan)
        estimates = [period[pos] if pos is not None else np.nan for period in by_period]
        consistency = (np.isfinite(coef) and len(estimates) >= 2 and np.isfinite(estimates).all()
                       and np.all(np.sign(estimates) == np.sign(coef)))
        rows.append({"group": group, "feature": col, "blocked_se": sem, "beta": coef,
                     "beta_low": coef - critical * sem, "beta_high": coef + critical * sem,
                     "p": 2 * student_t.sf(abs(coef / sem), df=df) if sem > 0 else np.nan,
                     "effect_direction_consistent": consistency,
                     **{f"period_{i + 1}_beta": value for i, value in enumerate(estimates)},
                     "status": ("train_collinear" if pos is None else
                                "test_rank_deficient" if not identified else
                                "insufficient_time_blocks" if not blocks.usable else "estimated")})
    for item, adjusted in zip(rows, fdr([row["p"] for row in rows])):
        item["q_fdr"] = adjusted
    return rows


def permutation_importance(model, features, group_order, names, y, blocks, opts):
    if not blocks.usable:
        return []
    n = blocks.order.size
    reg, cls = model.regression, model.classifier
    if reg is None:
        return []
    x = np.column_stack([features["test"][group][:n] for group in group_order])
    p, probability = model.predict(x, n)
    mask = abs(y[:n]) > opts.neutral
    target = y[:n]
    mae = abs(p - target).mean()
    auc0 = safe_auc(target[mask] > 0, probability[mask])
    reg_coefs = reg.coef_ * model.bias_scale
    logit = cls.decision_function(x) if cls is not None else np.zeros(n)
    cls_coefs = cls.coef_[0] if cls is not None else np.zeros(x.shape[1])
    specs = []
    offset = 0
    for group in group_order:
        cols = names[group]
        specs.append(("group", group, slice(offset, offset + len(cols))))
        if group == "stats" or group == "hidden" or group == "exog":
            count = opts.deep_quantiles if group == "hidden" else len(cols)
            specs.extend(("feature", c, slice(offset + i, offset + i + 1)) for i, c in enumerate(cols[:count]))
        offset += len(cols)
    rows = []
    for level, name, indices in specs:
        pr = x[:, indices] @ reg_coefs[indices]
        pc = x[:, indices] @ cls_coefs[indices]
        changes, aucs = [], []
        rng = np.random.default_rng(opts.seed + 303)
        for _ in range(opts.importance_repeats):
            perm = blocks.permute(rng)
            changes.append(abs(p + pr[perm] - pr - target).mean() - mae)
            aucs.append(auc0 - safe_auc(target[mask] > 0, (logit + pc[perm] - pc)[mask]))
        rows.append({"level": level, "feature_or_group": name, "windows": n, "model": "All/linear",
                     "mae_increase": np.mean(changes), "mae_permutation_sd": np.std(changes),
                     "auc_drop": np.mean(aucs), "auc_permutation_sd": np.std(aucs)})
    return rows
