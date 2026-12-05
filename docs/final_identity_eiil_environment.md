# FPEM 最终完整输出梯度 EIIL：实现审计（2026-12-04）

**最新完整方法与默认运行组合：** [FPEM 正式方法](fpem_final_method.md)。环境发现协议保持 v2；后续默认改为全模型 F03、collision R3 和 Gaussian Prior Flow。

## 正式入口与旧方法隔离

`tools/run_fpem.py`（点预测、严格时间前向概率训练）和
`tools/run_fpem_colab_short_probability.py`（24→24 概率实验）默认均为
`identity_entropy` 协议。这个名称保留兼容已有命令，它的环境发现版本为
`identity_tensor_eiil_sample_level_v2`。`--env-num` 是统一环境数量，默认 3，
下游 F03、R3 专家、Router 和环境条件 Flow 使用同一 K。

旧 `PredictiveConflictEnvironment` 使用全局 scale/bias 的两个梯度坐标，
与本方法不等价。旧的独立实验入口、教师缓存和训练接口默认拒绝该路径；
仅复现历史研究时可显式设置 `FPEM_ALLOW_LEGACY_EIIL=1`。
只读历史 checkpoint 回放仍可使用 `--point-protocol legacy --mode test`。
详见 [旧方法调用链隔离审计](legacy_eiil_isolation.md)。

## 数学和代码对照

| 数学操作 | 实际实现 |
| --- | --- |
| 冻结 A0，获得 TRAIN 完整预测 P、真实标签 Y，均为 `[N,T,C]` | `fpem_tslib_data.load_a0/train_a0/extract_split`；正式入口检查 A0 的 `requires_grad=False`，先提取 TRAIN 再发现环境，不用 F03/R3 的输出 |
| 共享探针 B=ones(T,C)，且不训练 B | `identity_tensor_eiil.identity_tensor_calibration` |
| `g_i=2*(P_i-Y_i)*P_i/(T*C)` | `identity_tensor_gradient`；在正式优化中 `_gradient_chunk` 按窗口分块，内部平铺只是对完整坐标的无损 reshape |
| `Q=softmax(logits)` | `IdentityTensorEIIL.fit` 的可训练样本 logits，小随机初始化，用固定 seed；与 B 的全一初始化独立 |
| `G_k=sum_i(q_ik*g_i)/(sum_i q_ik+1e-12)` | `identity_tensor_objective_and_logit_grad` 第一遍分块累积完整梯度 |
| `J=sum_k ||G_k||_F²-lambda_balance*sum_k(m_k-1/K)²` | 相同函数第二遍对 logits 精确求导，Adam 最小化 `-J`；`--eiil-balance 0` 可关闭 balance，不添加熵正则 |
| `p(X)=softmax(Router(X))` 与软标签 CE | `SampleHistoryRouter`、`fit_history_router`；输入为只从 X 得到的逐通道 64 维标准化插值历史键，再汇总通道均值、标准差、最小值、最大值；完全不使用 Y、残差、误差或梯度作为输入 |
| 多阶段共用 p，TEST 只读 X | `prepare_environment` 与 `run_identity_entropy_stages`；正式训练在所有下游 stage 前加载同一冻结 Router，F03 的逐通道接口只广播同一窗口 p；R3/Flow 继续用历史 Router，推理不重新学习环境 |

第二遍求导公式（环境质量 `M_k=sum_i q_ik`）：
`dJ/dq_ik=2*(<g_i,G_k>-||G_k||²)/(M_k+eps)-2*lambda_balance*(m_k-1/K)/N`。
再与 softmax 雅可比相乘得到 logits 梯度。探针和梯度计算采用 CPU float64，
空间随分块上限变化，不长期保存 `[N,T,C]` 梯度缓存。没有 scale/bias 压缩或梯度范数压缩。
梯度范数、环境质量、目标值和逐步 trace 均写入环境元数据。
balance 是软正则，不保证硬均衡；实际质量应以归档指标为准。

环境识别熵 `H_env=-sum_k p_k log(p_k)/log(K)` 和置信度 `1-H_env`
由 `IdentityEntropyPredictor.details` 使用原始归一化 p 计算；
二阶 R3 权重 `p²` 如启用只用于可见修正，不改变 Router、教师、F03 或 Flow 的概率。
环境内残差不确定性仍由既有条件 Flow 建模，不进入 EIIL 目标。

## 共享归档与复用

`utils/fpem_environment_artifacts.py` 以不可变、原子发布的方式保存环境资产：

```text
artifact_registry/
  A0/<dataset>/pred_<T>/exog_<on|off>/<backbone>/seed_<S>/<run_id>/
  environments/<dataset>/pred_<T>/exog_<on|off>/<backbone>/seed_<S>/<config_sha256>/
    assignments_train.npz   # sample_id [N], q [N,K]
    router.pt               # 结构配置、权重及训练信息
    environment_meta.json   # 完整配置、数据指纹、哈希及诊断
  experiments/<dataset>/pred_<T>/exog_<on|off>/<backbone>/seed_<S>/<run_id>/<variant>/
```

环境目录不依赖下游 run_id、F03/R3 超参数或选择策略。同一 A0、数据、抽取样本、
EIIL 与 Router 配置下，下一次实验整对复用 Q 和 Router，**不会重新发现或训练 Router**。
不同 A0 SHA、CSV 内容 SHA、seq_len、pred_len、C、K、EIIL 优化参数、随机种子、
Router 配置、历史特征协议、归一化统计、TRAIN 范围或有序 sample_id 会进入不同配置哈希。
加载时校验完整元信息、文件 SHA、ID/概率形状、每行质量、Router 结构与权重，损坏或不完整时报错，
不自动覆盖。每个下游 run 的 `teacher_q.json` 或 `metadata/teacher_q.json` 保存共享资产引用，
checkpoint 留下 Router 状态便于独立回放，并绑定教师、Router 和 A0 哈希。
旧版环境缓存不会冒充 v2 资产。

严格概率预测仍使用前段 TRAIN 冻结的 A0 与相同的 prefix scaler。
独立后段 TRAIN 才构造 Flow 残差，full-TRAIN 与前缀训练的环境归档不会混用。
标准 VAL/TEST 未来不写入教师文件。shuffle 只是明确的负对照：打乱已有教师标签、
另训对照 Router，不再次计算 EIIL 教师，不覆盖主 Router。

## 使用

```bash
python tools/run_fpem.py --backbone PatchTST --dataset ETTh1 --pred-len 96 \
  --exog off --run-id final_eiil --env-num 3 --eiil-balance 1 \
  --variants A0 F03 R3 F03+R3 R3trick shuffle --gpu 0
```

默认锁定已归档 A0（可用 `--a0-run`/`--a0-sha256` 显式指定）；
不存在 A0 时仍需使用 `--train-missing-a0 --a0-config`。不需要额外的环境保存开关。
短期概率任务可用统一入口 `--mode probability --a0-config ...`；其严格前向留出
必须使用对应前缀 A0，而不能冒用 full-TRAIN A0。默认 Gaussian Prior Flow 保持 100 条样本 CRPS。

## 验证范围与限制

本轮合并回归共 **44 项 CPU 测试通过**，包含统一点预测及两个概率入口的合成数据集端到端验证。

- 精确全一 B、完整梯度和手算/自动微分、解析 logits 梯度（包括小质量）、
  真实目标与软质量、合成反向梯度群体、固定种子复现、A0 不变、历史软标签 Router。
- 缓存正确、配置/数据/A0/ID 改变时隔离、损坏校验、重新执行不重复拟合。
- 正式统一入口进行小规模合成 CPU 实际调用：先 TRAIN 后 VAL/TEST；同一教师 Router
  支撑多个 stage 和独立 run_id，推理回放一致；K=2 的下游和 Gaussian Prior Flow 验证非硬编码。
- 历史旧方法明确阻断、旧 checkpoint 可回放；原 R3 熵/二阶权重和 TSLib 评价测试回归。

这里只运行合成数据的自动化测试；没有启动真实数据的正式 GPU 实验或覆盖既有实验结果。
真实数据的分组质量、平衡程度、Router 可辨识性与预测收益必须由未来实验检验。
