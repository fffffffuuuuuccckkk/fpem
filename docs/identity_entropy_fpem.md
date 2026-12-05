# FPEM：Identity EIIL 与两级不确定性

**当前默认下游架构已更新：** [全模型 F03、概率加权 R3 与 Gaussian Prior Flow](fpem_final_method.md)。本文的 Head-only 与 Shannon 处理描述保留为历史消融。

**正式环境发现默认协议：** [完整输出梯度 EIIL v2 与共享环境归档](final_identity_eiil_environment.md)。
不再隐式使用旧二维 EIIL；TRAIN 教师与 Router 按配置哈希共享保存于 `environments/.../seed_<S>/`。

**可选 R3 变体：** [环境一致性二阶概率加权](collision_weighted_r3.md)，通过
`--r3-weighting collision` 启用；下文描述原默认 `entropy` 方案。

**最新概率预测版本：** [软环境条件 Gaussian Prior Flow](environment_gaussian_prior_flow.md)。
默认使用各环境 TRAIN 残差高斯先验，最终总共 100 条预测轨迹计算原 CRPS；不计算区间。
下文旧 `environment_mixture` 带权区间流程保留为历史对照，需显式指定该家族/模式。

## 方法与训练顺序

正式入口默认使用 `--point-protocol identity_entropy`；旧 `legacy` 点预测、旧概率
Flow、Complementary Residual Modulation、旧 checkpoint 和结果均保持可复现。
三种 Backbone 沿用原 A0 编码器和统一 TSLib 前向、数据切分、评价、归档。

1. 冻结 A0。按**多变量预测窗口**而非单通道样本建立 Identity Tensor
   `W=1[T,C]` 的逐样本梯度 `g_i=2*(p_i-y_i)*p_i/(T*C)`。p/y 都在实际
   数据集标准化或严格前缀标准化坐标中（包含模型恢复的历史均值）。
   为每个样本优化 K=3 的 logits，最大化
   `sum_e ||sum_i(q_ie*g_i)/sum_i(q_ie)||² - lambda_b*sum_e(mean(q_e)-1/K)²`。
   使用分块二遍解析梯度，不永久保存巨大梯度矩阵。
2. 用 TRAIN teacher soft q 监督一个历史键 Router（每通道 64-D 历史键
   的均值、标准差、最小值、最大值汇总）；soft-label CE。推理得到
   `q[B,K]`，绝不读取未来。`U_env = -sum(q*log(q))/log(K)`。
3. F03 保留现有直接线性头、MSE/Soft-IRM、学习率和约束权重搜索、
   A0-safe interpolation。只把 Router 的同一个样本 q 广播到原 F03
   的 `[window,channel]` 接口。Backbone 保持冻结。
4. 在 F03 最优预测头冻结后，以 F03 输出和历史键作为原三环境线性/tanh
   专家输入。优化每个完整窗口的
   `(1-U_env)*MSE(F03+Delta,Y) + lambda_r*U_env*mean(Delta²)`，
   `Delta=sum_e q_e*delta_e`。F03、Router 与目标均 detach；不在推理
   时额外乘 `1-U_env`，也不增加门控网络。R3 epoch 0 恢复原锚点。
5. 共享残差库保存 `r=Y-F03-Delta [N,T,C]`、历史 Router `q[N,3]`、
   sample ID，不按环境复制轨迹。严格概率训练默认来自隔离的后段 TRAIN，
   而非点模型拟合残差。一个共享环境条件 Flow 以 K 个可学习 embedding
   区分环境，并用共享低秩跨通道速度混合建模变量间关联。每个环境训练
   使用所有合法残差及相应 q 权重：对均匀 mini-batch 的单样本使用
   `q_ie*N/(K*(N_e+epsilon))`，`N_e=sum_TRAIN q_ie`；这正是全 TRAIN 加权目标的
   无偏 mini-batch 估计。残差直接处于 TSLib 标准化尺度，无额外手动
   方差调制/CRPS 宽度损失。
6. 测试对每个环境用同一 Flow 各生成 M 条**整段多变量残差轨迹**，
   再加到冻结的 F03+R3 点预测。全部 K*M 条轨迹参与混合，单条权重
   `q_e/M`；不再随机选择环境。95% 区间用加权经验 CDF 的 2.5%/97.5%
   分位数计算。CRPS、WIS、PICP、MPIW 均按同一加权分布评价。
   point MSE/MAE 始终针对固定的 F03+R3 点预测，而非 Flow 样本均值。
   样本均值 MSE/MAE 单独用于概率诊断。

第一层是历史环境分类熵；第二层由条件 Flow 自身的残差分布学习。
直接用同一批预测样本计算逐位置 `within = sum_e q_e Var(r|X,e)`
和 `between = sum_e q_e (mu_e - sum_j q_j mu_j)^2`，两者之和为总方差。
`U_res` 为 within 在 [T,C] 上的均值，仅记录，不用于调制采样。
`test_uncertainty.csv` 保存全部测试窗口的熵、环境概率、各环境残差方差、
环境内和环境间不确定性、区间宽度。
使用共同随机噪声估计条件均值，减少 Monte Carlo 误差。高环境熵并不
必然使区间增宽：如果条件分布相近，环境间差异仍可很小。上述区间是
未经覆盖校准的预测区间，不能由公式保证 95% 实际覆盖率。

## 点预测：复用现有 A0

```bash
python tools/run_fpem.py --backbone PatchTST --dataset ETTh1 --pred-len 96 \
  --exog off --point-protocol identity_entropy --run-id identity_entropy_v1 \
  --variants A0 F03 R3 F03+R3 R3trick shuffle \
  --eiil-steps 50 --eiil-lr 0.1 --eiil-balance 1 \
  --r3-entropy-lambdas 0.1,1 --gpu 0
```

通过 `--a0-run` 或 `--a0-sha256` 锁定现有 A0；无 A0 时沿用原
`--train-missing-a0 --a0-config ...` 接口。新 teacher 只有在 A0 SHA、
CSV SHA、窗口样本 ID、采样 stride 和 EIIL 配置均相同时才复用；旧 q 不会
混入。`F03+R3` 是 F03→冻结→R3 的**正向**新协议，归档名称
`F03+R3_forward_entropy`，与旧 `F03+R3_reverse` 区分。`R3trick` 延续
训练以 F03 为残差锚点、推理用 A0 的独立消融；`shuffle` 打乱 TRAIN
teacher 的连续时间块，再训练相同新架构。点预测默认 VAL 选，若显式
`--selection-split test`，则 TEST 结果仅为探索性开发集成绩。

## 完整概率训练：严格时间前向留出

任意已支持的 Backbone 配置可使用统一入口（此模式不会把普通 FULL-TRAIN
A0 误当成严格 OOF 前缀模型）。`a0-config.json` 使用原 A0 模型配置格式，
包括 dataset、backbone、seq_len、pred_len、enc_in、data_path 等。

```bash
python tools/run_fpem.py --backbone iTransformer --dataset ExchangeRate --pred-len 24 \
  --exog off --point-protocol identity_entropy --mode probability --flow-family environment_mixture \
  --a0-config /path/to/base_run_config.json --run-id identity_probability24 \
  --flow-lrs 0.0001 0.0003 --flow-epochs 5 --flow-samples 100 --gpu 0
```

早段约 50% TRAIN 拟合 A0/Router/F03/R3，隔离后的内层 TRAIN 时间段选择
A0/F03/R3，后段 TRAIN 生成残差训练 Flow。前缀与后段之间以
`seq_len+pred_len` 个起始位置隔离。前缀 A0 的归一化只使用它的拟合数据，
绝不使用后段 Flow 标签。Flow LR/epoch 由标准 VAL CRPS 决定，最终 TEST
全部 stride-one 窗口仅评估。指标转换回标准 TSLib 全 TRAIN 标准化尺度。
这是单次严格前向留出，不是多折 OOF。输出中的前缀 A0 独立保存，
不会替换已有 full-TRAIN A0。若数据太短导致隔离块不足，程序会明确报错，
不会偷偷放宽 purge 或用训练内残差冒充留出残差。可通过 `--resume` 在
完全匹配协议时复用已完成阶段。

默认输出位于 registry 的 `experiments/<dataset>/pred_<H>/exog_*/<backbone>/seed_<S>/<run>/`，包括
`protocol.json`, `a0.pt`, `point_bundles.pt`, `teacher_q.json`（共享环境资产引用），
`flow_residual_bank.npz`（r/q/sample_id）, `flow_residual_bank.json`,
`flow/environment_mixture/best.pt`, `point_metrics.csv`, `flow_metrics.csv`,
`metrics.json`。残差 bank 是本方法必需数据；没有保存全量 H 特征缓存。
大通道数据建议减少 `--extract-batch-size`、`--flow-batch-size`、
`--flow-chunk-size` 或提高 TRAIN stride 以维持单卡内存，TEST stride
始终为 1。`--flow-val-samples` 与 `--flow-samples` 分别控制 VAL 和 TEST
**每个环境**的采样数，正式 TEST 若 M=100、K=3，则总共 300 条带权轨迹。
旧 Flow 的这些参数仍是总采样数。见 [软环境加权 Flow 说明](soft_environment_weighted_flow.md)。

Colab 原 ExchangeRate 24→24 脚本也支持：

```bash
python tools/run_fpem_colab_short_probability.py \
  --point-protocol identity_entropy --flow-modes environment_mixture baseline \
  --data-root dataset/all_datasets/exchange_rate \
  --output-dir /content/drive/MyDrive/fpem_identity_24 --gpu 0
```

已有严格全点系统前向 OOF 导出时可使用 `run_fpem.py --mode flow
--flow-family environment_mixture --flow-modes mixture --flow-input-dir ...`。
要求 manifest 的 `model_id=EIIL3_IDENTITY_F03_ENTROPY_R3`，`q_source=history_router`，
q 为全样本归一化 `[N,K]`（亦可接受完全相同的通道广播，不接受 NULL 或
通道各自独立的 q）。原有完整时间范围、组件哈希和 OOF 检查仍生效。
外部导出 runner 保存单份并可 mmap 的 residual/q/sample_id NPY bank。

## 验证范围

CPU 单元测试覆盖 EIIL 解析梯度与自动微分对齐、软标签 Router、R3 熵极端与
detach、共享 Flow 的全 TRAIN 加权目标、整轨迹环境采样、方差分解、
训练→归档→TSLib TEST 回放、严格留出概率训练及断点恢复。此前真实
实验不属于本新协议，新的真实数据性能必须另行验证。
