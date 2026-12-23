# 统一模型产物路径

两台服务器各自维护本机目录，不自动从另一台补数据：

`/data/OuXiaoyu/Time-Series-Library-FPEM/results/artifact_registry/`

## A0

`A0/<dataset>/pred_<H>/exog_on|exog_off/<backbone>/seed_<S>/<run_id>/checkpoint.pt`

同层 `preferred/checkpoint.pt` 是默认读取入口。优先本轮修正后的 global 周期融合 A0，其次其他本轮 A0，最后旧 reference；不依据测试指标自动挑选。同一层仍保留各来源版本。新实验若指定历史 A0，应通过 `index.jsonl` 的 SHA256 找到精确版本，不能直接替换成 preferred。

新训练的 A0 写入新的 run_id，保存 checkpoint.pt、provenance.json、模型配置、指标及完成标记，再发布 preferred；不要覆盖任何既有 checkpoint 或通过 preferred 写权重。

## 搜索与消融

`experiments/<dataset>/pred_<H>/exog_on|exog_off/<backbone>/seed_<S>/<run_id>/<variant>/`

variant 包括 F03、R3、F03+R3_forward、F03+R3_reverse、R3_trick 和其他 ablation_*。

- checkpoint.pt：该变体主要权重。F03/R3 头不是可独立运行的完整 backbone。
- dependencies/：可解析的 A0、router、配套 F03 或 R3 权重。
- provenance.json：来源、SHA256、指标、选择协议、依赖及 inference_ready。
- 上层 metadata/ 保存原实验配置、完整 metrics/search 文件；_assets/ 保留源 case 的权重。
- F03+R3_forward 使用 selected_safe_head + Safe_F03_r3。
- F03+R3_reverse 使用 selected_r3_aware_f03 + 原始 A0_no_F03_r3。
- R3_trick 明确为训练 Y-F03、推理加到 A0 的故意任务错配对照，不能当作普通 R3。
- A0 格式保持原样：本轮通常是 model_config/state_dict，旧 shared_reference 有自己的格式。读取时遵守来源格式，不能只按统一文件名推断结构。

新实验从这个目录读 A0，并将搜索与消融结果直接写入新的 run_id；保留原有训练/选参/评价协议。先写临时目录并校验，完成后再发布，不覆盖历史版本。

## 索引、更新和边界

- index.jsonl：每个权重的来源、分类、指标和依赖。
- by_sha256.json：哈希到本机已归档权重的映射。
- catalog_report.json：本机收录数、缺失依赖、跳过原因。
- 归档权重优先使用硬链接以节约磁盘，跨文件系统回退复制；原路径删除不影响已归档硬链接。权重必须视为不可变，禁止原地 torch.save 覆盖。
- 原实验仍保留，未完成 case 不归档；token downstream 的中间 complete 不算最终完成，必须有 downstream_complete。
- 已完成权重若缺少配套资产仍保留，但 inference_ready=false，不能当成完整可运行模型。
- 旧目录增量收录工具：`/data/OuXiaoyu/miniconda3/envs/basicts/bin/python tools/build_artifact_registry.py`。
- 本次没有改正在运行的训练入口；未来修改或新建实验入口必须采用此路径。旧任务完成后运行收录工具即可。
