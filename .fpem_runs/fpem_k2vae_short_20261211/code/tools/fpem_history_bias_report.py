"""Write the preregistered probe comparisons, figures and reproducible reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve

from tools.fpem_history_bias_statistics import CORE, SPLITS, bounds


COLORS = {"A": "#666C75", "B": "#596893", "C": "#BC7234", "D": "#3D8B78", "E": "#285082",
          "F": "#795688", "G": "#246F9A", "X": "#C59654"}
LABELS = {"A": "Train mean / prevalence", "B": "Calendar + position", "C": "A0 output", "D": "History statistics",
          "E": "Frozen target-history representation", "F": "History representation + calendar tokens",
          "G": "History representation + A0 output", "X": "Calendar tokens only"}


def _save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def selected(rows, group, task):
    return next((row for row in rows if row["split"] == "test" and row["group"] == group
                 and row[f"val_selected_{task}"]), None)


def _scatter(ax, x, y, label, color):
    idx = np.linspace(0, len(x) - 1, min(6000, len(x)), dtype=int)
    limit = (min(x.min(), y.min()), max(x.max(), y.max()))
    ax.scatter(x[idx], y[idx], color=color, s=5, alpha=.23, edgecolor="none", rasterized=True)
    ax.plot(limit, limit, color="#666666", linestyle=":", linewidth=1)
    ax.set(xlabel=f"Observed {label}", ylabel=f"Predicted {label}")


def _point_metric_plot(ax, rows, groups, name, title):
    for i, group in enumerate(groups):
        row = selected(rows, group, "reg" if name != "auc" else "cls")
        if row is None:
            continue
        lo, hi = row.get(name + "_low"), row.get(name + "_high")
        if lo is not None and np.isfinite(lo) and np.isfinite(hi):
            ax.vlines(i, lo, hi, color=COLORS[group], lw=1.5)
        ax.scatter(i, row[name], color=COLORS[group], s=32, zorder=3)
    ax.set_xticks(range(len(groups)), groups)
    ax.set(title=title, ylabel=name.upper().replace("R2", "R²"))
    ax.grid(axis="y", alpha=.22)


def make_figures(out, records, tables, predictions, reg, cls, gpred, opts):
    test = records["test"]
    y = test["bias"]
    rows = tables["metrics"]
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.constrained_layout.use": True})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    ax[0].hist(y, bins=55, color="#285082", alpha=.86, density=True)
    ax[0].axvspan(-opts.neutral, opts.neutral, color="#b6beca", alpha=.35)
    ax[0].axvline(0, color="#636363", ls=":", lw=1)
    ax[0].set(xlabel="Signed standardized bias", ylabel="Density")
    levels = np.histogram_bin_edges(np.r_[test["target_level"], test["forecast_level"]], bins=45)
    for field, name, color in (("target_level", "Actual future", "#3D8B78"), ("forecast_level", "Frozen A0", "#BC7234")):
        ax[1].hist(test[field], bins=levels, label=name, histtype="step", lw=1.55, color=color, density=True)
    ax[1].set(xlabel="Future level in loader units", ylabel="Density")
    ax[1].legend(frameon=False)
    _save(fig, figures, "01_bias_distribution")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3))
    for plot, group in zip(ax, ("E", "G")):
        if group in reg:
            _scatter(plot, y, predictions["test", group, reg[group]][0], "bias", COLORS[group])
            plot.set_title(f"{group} / {reg[group]}")
    _save(fig, figures, "02_bias_prediction")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    groups = [g for g in CORE if g in reg]
    for plot, name in zip(ax, ("r2", "mae")):
        _point_metric_plot(plot, rows, groups, name, "Independent TEST")
    _save(fig, figures, "03_regression_comparison")

    fig, ax = plt.subplots(figsize=(4.1, 3.5))
    mask = abs(y) > opts.neutral
    if len(np.unique(y[mask] > 0)) == 2:
        for group in groups + (["X"] if "X" in cls else []):
            row = selected(rows, group, "cls")
            q = predictions["test", group, cls[group]][1]
            fp, tp, _ = roc_curve(y[mask] > 0, q[mask])
            ax.plot(fp, tp, color=COLORS[group], lw=1.25, label=f"{group}  {row['auc']:.3f}")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(.5, .45, "Eligible TEST has fewer than two classes", ha="center", transform=ax.transAxes)
    ax.plot((0, 1), (0, 1), color="#777777", ls=":", linewidth=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate")
    _save(fig, figures, "04_direction_roc")

    data = tables["feature_quantiles"]
    hidden = next((row["feature"] for row in data if row["source"] == "hidden"), None)
    featured = ["history_last_mean", "history_slope_mean"] + ([hidden] if hidden else [])
    fig, axs = plt.subplots(1, len(featured), figsize=(3.0 * len(featured), 2.8), squeeze=False)
    for ax, name in zip(axs[0], featured):
        series = [row for row in data if row["feature"] == name]
        overall = [r for r in series if not r["time_period"]]
        ix = [r["quantile_bin"] for r in overall]
        ax.plot(ix, [r["bias_mean"] for r in overall], "o-", color=COLORS["E"])
        ax.fill_between(ix, [r["bias_low"] for r in overall], [r["bias_high"] for r in overall],
                        color=COLORS["E"], alpha=.20)
        for block in range(1, opts.time_blocks + 1):
            period = [r for r in series if r["time_period"] == block]
            if period:
                ax.plot([r["quantile_bin"] for r in period], [r["bias_mean"] for r in period],
                        color="#8492A3", alpha=.45, lw=1)
        ax.axhline(0, color="#666666", ls=":", lw=1)
        ax.set(xlabel="TRAIN-defined quantile bin", ylabel="Mean signed TEST bias",
               title=name.replace("history_", "").replace("_", " "))
    _save(fig, figures, "05_feature_quantiles")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    inputs = [g for g in ("D", "E", "X", "F") if g in reg]
    for plot, name in zip(ax, ("mae", "auc")):
        _point_metric_plot(plot, rows, inputs, name, "History and calendar probes")
    if "X" not in reg:
        fig.suptitle("Calendar-token input unavailable for this configuration", fontsize=9)
    _save(fig, figures, "06_feature_ablation")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for plot, (metric, families) in zip(ax, (("mae", reg), ("auc", cls))):
        for group in (g for g in ("A", "C", "D", "E", "F", "G") if g in families):
            pieces = [r for r in tables["time_metrics"] if r["group"] == group and r["family"] == families[group]]
            plot.plot([r["period"] for r in pieces], [r[metric] for r in pieces],
                      "o-", ms=3, lw=1.1, color=COLORS[group], label=group)
        plot.set(xlabel="Chronological TEST period", ylabel=metric.upper())
        plot.legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, figures, "07_time_stability")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    values = gpred.get("E", gpred["A"])
    _scatter(ax[0], values[:, 0], values[:, 1], "scalar calibration gradient", COLORS["E"])
    _scatter(ax[1], values[:, 2], values[:, 3], "gradient norm", COLORS["E"])
    _save(fig, figures, "08_calibration_gradient")


def fmt(value):
    return "—" if value is None or not np.isfinite(value) else f"{value:.4f}"


def _gain_text(row, metric):
    if row is None or not np.isfinite(row[metric + "_low"]):
        return "证据不足"
    status = "支持改善" if row[metric + "_low"] > 0 else (
        "支持退化" if row[metric + "_high"] < 0 else "区间跨零")
    return f"{fmt(row[metric])} [{fmt(row[metric + '_low'])}, {fmt(row[metric + '_high'])}]，{status}"


def _markdown(rows, header):
    cols = len(header)
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * cols) + "|",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def _test_summary(records, blocks, tables, reg, cls, opts):
    y = records["test"]["bias"]
    means = [y[ids].mean() for ids in blocks.bootstrap()]
    low, high = bounds(means)
    rows = tables["metrics"]
    matched = {(r["candidate"], r["control"]): r for r in tables["paired_comparisons"]}
    test_e = selected(rows, "E", "cls")
    by_group = {group: [r["auc"] for r in tables["time_metrics"]
                       if r["group"] == group and r["family"] == cls.get(group)] for group in ("D", "E")}
    e_over_a = matched.get(("E", "A"), {})
    supported = []
    for group in by_group:
        row = selected(rows, group, "cls")
        if row and row["auc_low"] > .5 and row["primary_direction_perm_fdr"] <= .05:
            supported.append(group)
    beyond = "E" in supported and all(matched.get(key, {}).get("auc_gain_low", np.nan) > 0
                                      for key in (("E", "D"), ("G", "C")))
    stable = [g for g in supported if len(by_group[g]) >= 2 and all(a > .5 for a in by_group[g])]
    association = spearmanr(y, records["test"]["gradient_scalar"]).statistic if np.std(y) and np.std(records["test"]["gradient_scalar"]) else np.nan
    return {"bias_mean": y.mean(), "bias_low": low, "bias_high": high,
            "bias_under": (y > opts.neutral).mean(), "bias_over": (y < -opts.neutral).mean(),
            "neutral_fraction": (abs(y) <= opts.neutral).mean(),
            "time_block_length_raw": opts.block_length, "time_block_length_sampled": blocks.size,
            "complete_time_blocks": blocks.full, "inferential_blocks_supported": blocks.usable,
            "test_reference_mse_standardized": records["test"]["mse_standardized"].mean(),
            "direction_supported": bool(supported), "direction_supported_groups": supported,
            "incremental_direction_supported": beyond, "direction_consistent_test_periods": bool(stable),
            "time_consistent_groups": stable,
            "d_period_auc": [float(a) if np.isfinite(a) else None for a in by_group["D"]],
            "e_period_auc": [float(a) if np.isfinite(a) else None for a in by_group["E"]],
            "delta_e_vs_mean_mae": e_over_a.get("mae_gain", np.nan), "spearman_bias_scalar_gradient": association,
            "hidden_test_auc": test_e["auc"] if test_e else np.nan}


def write_case(out, metadata, records, blocks, intervals, tables, predictions, reg, cls, gpred, opts):
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    point_tables, offset_channel, offset_step = [], [], []
    scalar_fields = ("sample_id", "origin", "bias", "bias_abs", "forecast_level", "target_level", "gradient_mean",
                     "gradient_norm", "gradient_scalar", "gradient_direction", "gradient_positive",
                     "gradient_negative", "gradient_zero")
    for split, arrays in records.items():
        table = pd.DataFrame({name: arrays[name] for name in scalar_fields})
        table.insert(0, "split", split)
        table["forecast_timestamp"] = pd.to_datetime(arrays["origin_timestamp"])
        table["neutral"] = abs(arrays["bias"]) <= opts.neutral
        table["underestimation"] = np.where(table["neutral"], np.nan, arrays["bias"] > 0)
        if split != "train":
            for group in reg:
                table[f"bias_prediction_{group}"] = predictions[split, group, reg[group]][0]
                table[f"under_probability_{group}"] = predictions[split, group, cls[group]][1]
        point_tables.append(table)
        offset_channel.extend({"split": split, "channel": c, "bias_mean": m}
                              for c, m in zip(metadata["channels"], arrays["bias_channel"].mean(0)))
        offset_step.extend({"split": split, "horizon_step": i + 1, "bias_mean": m}
                           for i, m in enumerate(arrays["bias_horizon"].mean(0)))
    pd.concat(point_tables, ignore_index=True).to_csv(out / "sample_bias.csv", index=False)
    pd.DataFrame(offset_channel).to_csv(out / "bias_by_channel.csv", index=False)
    pd.DataFrame(offset_step).to_csv(out / "bias_by_horizon.csv", index=False)
    np.savez_compressed(out / "gradient_test_scalar_and_norm_predictions.npz", **gpred)
    summary = _test_summary(records, blocks, tables, reg, cls, opts)
    (out / "protocol.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, default=lambda v: v.item(), indent=2) + "\n", encoding="utf-8")
    make_figures(out, records, tables, predictions, reg, cls, gpred, opts)

    model_rows = [(r["group"], r["family"], fmt(r["r2"]), fmt(r["mae"]), fmt(r["rmse"]),
                   fmt(100 * r["mae_gain_vs_mean"]), fmt(r["auc"]), fmt(r["pr_auc"]),
                   fmt(r["balanced_accuracy"]), fmt(r["f1"]), fmt(r["precision"]), fmt(r["recall"]))
                  for r in tables["metrics"] if r["split"] == "test"]
    paired = [(r["candidate"], r["control"], _gain_text(r, "mae_gain"), _gain_text(r, "auc_gain"))
              for r in tables["paired_comparisons"]]
    coefs = [(r["feature"], fmt(r["beta"]), fmt(r["beta_low"]), fmt(r["beta_high"]), fmt(r["q_fdr"]),
              "是" if r["effect_direction_consistent"] else "证据不足")
             for r in tables["conditional_coefficients"] if r["group"] in ("stats", "hidden", "exog")
             and r["q_fdr"] <= .05]
    gradients = [(r["group"], r["representation"], fmt(r["vector_r2"]), fmt(r["vector_mae"]),
                  fmt(r["direction_agreement"]), fmt(r["norm_mae"])) for r in tables["gradient_metrics"]]
    high = [r for r in tables["gradient_metrics"] if r["group"] == "E" and r["representation"] == "raw"]
    counts = ", ".join(f"{s.upper()} {x['n_windows']}" for s, x in metadata["splits"].items())
    ci = f"[{fmt(summary['bias_low'])}, {fmt(summary['bias_high'])}]"
    exog = (f"历史日历编码 {metadata['exog_source']}" if metadata["exog_source"] else "关闭，F 与 X 标记为缺失")
    layer = ("DLinear 冻结的季节和趋势分解输入"
             if metadata["backbone"] == "dlinear" else "冻结编码器的目标历史 token，一致使用通道和时间池化")
    strings = [
        f"# 历史感受野与 A0 整体偏移 | {metadata['dataset']}-{metadata['horizon']} {metadata['backbone']} {metadata['exog']}",
        "## 定义与协议",
        ("正偏移表示 A0 整体低估。响应为真实未来减 A0 预测后按 TRAIN 变量尺度标准化，再跨预测步和通道取均值。"
         "已标准化的 TSLib 输出直接相减。回归使用全部窗口，分类排除绝对偏移小于或等于中性阈值的窗口。"),
        f"A0 SHA256 为 {metadata['a0_sha256']}。感受野长度为 {metadata['seq_len']}，采样间隔为 {metadata['native_cadence']}。"
        f"窗口数为 {counts}。中性阈值为 {opts.neutral:g}，TEST 中性比例为 {summary['neutral_fraction']:.1%}。",
        f"历史表示取自{layer}。外生输入为{exog}。探针和预处理在 TRAIN 拟合，超参数、模型族和方向阈值由 VAL 决定。",
        "\n".join(f"- {s.upper()} 的预测目标从 {x['first_forecast']} 到 {x['last_forecast']}。"
                  for s, x in metadata["splits"].items()),
        ("A 为 TRAIN 均值和正类比例。B 仅用时间。C 仅用 A0 未来输出的固定池化表示。D 仅用历史统计量。"
         "E 仅用目标历史表示。F 为 E 加历史日历 token。G 为 E 加 C。X 为日历 token 单独组。"
         "全输入和移除特征组的消融统一使用线性探针，A–G 固定使用 Ridge/Logistic 和一层 MLP。"),
        "## TEST 结果",
        f"平均标准化偏移为 {fmt(summary['bias_mean'])}，时间块 Bootstrap 95% 区间 {ci}。"
        f"使用 {blocks.full} 个完整时间块，每块覆盖约 {opts.block_length} 个原始时间步。",
        _markdown(model_rows, ["组", "模型", "R²", "MAE", "RMSE", "MAE改善%", "ROC-AUC", "PR-AUC",
                               "平衡准确率", "F1", "Precision", "Recall"]),
        "主要配对差值以改善为正，区间为 TEST 时间块 Bootstrap 95% CI。回归与分类各自按 VAL 选定模型。",
        _markdown(paired, ["候选", "对照", "MAE 增量", "AUC 增量"]),
        "## 时间稳定性与历史特征",
        f"D 在预先划定的 TEST 时段的 ROC-AUC 为 {', '.join(fmt(v) for v in summary['d_period_auc']) or '—'}。"
        f"E 为 {', '.join(fmt(v) for v in summary['e_period_auc']) or '—'}。",
        ("分位点和方向幅度分箱均由 TRAIN 确定。条件回归在 TEST 上估计预指定的描述性关联，"
         "控制同一设计内的其他历史统计量、时间、A0 输出及可用日历输入。标准误按时间块聚类，显著性经 BH-FDR 校正。"),
        (_markdown(coefs, ["历史特征", "系数", "95%下界", "95%上界", "FDR q", "各时段系数同号"])
         if coefs else "条件分析中暂无通过 5% FDR 的历史或外生特征。"),
        ("真实对齐和置换对齐的比较保持每块内部的时间顺序。模型性能置换在预定的时间层内进行，"
         "条件回归与 Bootstrap 区间受测试时间跨度和跨块相关性限制。分位点、幅度分组和重要性见各自 CSV。"),
        "## 输出校准梯度",
        ("梯度使用现有全输出校准探针，在单位乘法校准处计算。逐坐标梯度之和等于标量乘法探针梯度。"
         "逐坐标报告原始梯度结果、TRAIN PCA 得分结果与重构回原坐标的结果。"
         "方向一致率为真实非零梯度与预测梯度内积为正的样本比例。"),
        f"TEST 上整体偏移与标量校准梯度的 Spearman 相关为 {fmt(summary['spearman_bias_scalar_gradient'])}。"
        + (f" E 的原始梯度向量 R² 为 {fmt(high[0]['vector_r2'])}。" if high else ""),
        _markdown(gradients, ["组", "梯度空间", "向量 R²", "向量 MAE", "方向一致率", "范数 MAE"]),
        "## 三个问题",
        ("1. 当前历史能否识别偏移方向？"
         + (f" {', '.join(summary['direction_supported_groups'])} 的 AUC 区间高于 0.5 且时间块置换通过 FDR 校正。"
            if summary["direction_supported"]
            else " 当前协议下证据不足。")),
        ("2. 历史表示是否超越简单统计量和 A0 输出？"
         + (" E 对 D、G 对 C 都有正向的配对 AUC 区间。" if summary["incremental_direction_supported"]
            else " 暂无跨两项主对照的一致证据，请结合上表的配对差值。")),
        ("3. 独立测试时段表现是否同向？"
         + (f" {', '.join(summary['time_consistent_groups'])} 在各 TEST 时段的 AUC 点估计均高于 0.5。"
            if summary["direction_consistent_test_periods"]
            else " 各时段的方向识别证据未达到预设一致性标准。")),
        ("结果适用于此冻结 A0、数据尺度与预测长度。TRAIN 残差来自已有 A0 的训练域，可能与未来时间段分布不同。"
         "对因果机制、未观测环境和其他预测器的泛化需要额外独立证据。"),
        "## 文件",
        ("全部指标见 metrics.csv，模型选择见 validation_selection.json。sample_bias.csv 与各 split 的 windows NPZ "
         "含样本索引与逐步、逐变量偏移。完整梯度保存在 calibration_gradient_<split>.npy，形状为 [N,H,C]。"
         "八组图在 figures/，图中的散点最多按时间等距显示 6000 个，评价保留全部所选 TEST 窗口。"),
    ]
    (out / "report.md").write_text("\n\n".join(strings) + "\n", encoding="utf-8")


def aggregate(manifest_path):
    from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry

    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    registry = ArtifactRegistry(Path(manifest["registry"]))
    root = path.parent
    aggregate_rows, comparisons, notes, case_table = [], [], [], []
    full_tables = {name: [] for name in ("metrics", "time_metrics", "amplitude_metrics", "gradient_metrics")}
    for case in manifest["cases"]:
        key = ArtifactKey(case["backbone"], case["dataset"], case["pred_len"], case["exog"], case["seed"])
        out = registry.variant_dir(key, manifest["run_id"], "HistoryBiasProbe")
        case_name = f"{key.backbone}/{key.dataset}-{key.horizon}/{key.exog}"
        if not (out / "complete.json").is_file():
            status = root / "logs" / f"{key.backbone}_{key.dataset}_{key.horizon}_{key.exog}.json"
            failed = status.is_file() and json.loads(status.read_text(encoding="utf-8"))["state"] == "failed"
            notes.append(f"- {case_name} {'运行失败，见 logs/' if failed else '等待完成'}。")
            continue
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        report = (out / "report.md").read_text(encoding="utf-8")
        aggregate_rows.append(dict(summary, case=case_name, a0_sha256=case["a0_sha256"], path=str(out)))
        csv = pd.read_csv(out / "paired_comparisons.csv")
        csv.insert(0, "case", case_name)
        comparisons.append(csv)
        for name, frames in full_tables.items():
            frame = pd.read_csv(out / f"{name}.csv")
            frame.insert(0, "case", case_name)
            frames.append(frame)
        metrics = full_tables["metrics"][-1]
        gradient = full_tables["gradient_metrics"][-1]
        er = selected(metrics.to_dict("records"), "E", "reg")
        gg = gradient[(gradient.group == "E") & (gradient.representation == "raw")]
        pairs = {(r["candidate"], r["control"]): r for r in csv.to_dict("records")}
        case_table.append([case_name, fmt(er["r2"]) if er else "—", fmt(summary["hidden_test_auc"]),
                           _gain_text(pairs.get(("G", "C")), "auc_gain"),
                           _gain_text(pairs.get(("F", "E")), "auc_gain"),
                           fmt(gg.iloc[0].vector_r2) if len(gg) else "—"])
        notes.append(f"- {case_name} 已完成。[完整报告]({out / 'report.md'})")
        if "## 三个问题" in report:
            notes.append(report.split("## 三个问题", 1)[1].split("## 文件", 1)[0].strip())
    for name, frame in (("case_summary.csv", pd.DataFrame(aggregate_rows)),
                        ("paired_comparisons.csv", pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame())):
        frame.to_csv(root / name, index=False)
    for name, frames in full_tables.items():
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(root / f"all_{name}.csv", index=False)
    total = len(aggregate_rows)
    findings = []
    for key, title in (("direction_supported", "历史能识别方向"),
                       ("incremental_direction_supported", "超越历史统计和 A0 输出"),
                       ("direction_consistent_test_periods", "跨 TEST 时段同向")):
        count = sum(bool(row[key]) for row in aggregate_rows)
        findings.append(f"- {title}。{count}/{total} 个已完成配置达到预设标准。")
    (root / "summary.md").write_text(
        "# 历史感受野偏移实验\n\n"
        f"已完成 {total}/{len(manifest['cases'])} 组。正式探针与超参数仅由 TRAIN/VAL 确定。\n\n"
        + "\n".join(findings) + "\n\n" + _markdown(case_table, ["配置", "E 偏移R²", "E 方向AUC",
             "G 对 C 的 AUC 增量", "F 对 E 的 AUC 增量", "E 原始梯度R²"])
        + "\n\n" + "\n\n".join(notes) + "\n", encoding="utf-8")
