# Soft Environment-conditioned Residual Flow Matching

历史消融版本：当前主概率预测改为 [Gaussian Prior + 100 total draws](environment_gaussian_prior_flow.md)，
不再默认使用本文每环境 M 条加权区间的方案。

本次仅改动概率分支与其训练/评价入口。环境发现、Router、F03、R3，以及
已保存的点预测 checkpoint 均保持原样。共享 Flow 网络、环境 Embedding、
原有跨通道速度混合层、Gaussian 噪声、线性 CFM 路径和积分器保持不变。

## 训练

先锁定 `point=F03+Delta`、历史 condition 与历史 Router 的 sample-level
`q[B,K]`，在原 TSLib 数据尺度构造 `r=truth-point [B,H,C]`。
实际计算沿用既有内部 `[B,C,H]` 转置，保留完整的时间与变量结构；没有
展平成不相干的单变量样本。本方案训练和解码的 scale 为全 1，不再由
预测的不确定性调节残差。

共享 CFM 在每个 mini-batch 计算 K 个环境的速度损失。均匀样本 mini-batch
中的权重为 `N * q_ie / (K * (N_e + 1e-8))`，N_e 在合法的整个 Flow TRAIN
残差库中预先统计。任何正概率不做阈值截断，不硬分组，Router 与点预测
和历史条件全部 detach。若某环境在整个 TRAIN 的质量恰好为 0，记录
`zero_support_environments`；该环境没有监督证据，不能宣称已学好其条件
分布。用户指定的所有环境采样规则仍然保留。

严格概率入口沿用早段 TRAIN 训练与选择点预测器、后段 purged TRAIN 拟合
Flow 的单次前向留出；已存在严格全点系统 OOF 导出时，独立 Flow runner
支持全部合法 OOF 残差。TRAIN/VAL/TEST 的 q 均由历史 Router 产生。

## 推理与评价

- `sample(..., num_samples=M)` 对全部 K 个环境各调用共享网络积分 M 条
  完整残差轨迹，得到 `y_samples[B,K*M,H,C]`；
  `sample_weights[B,K*M]` 按环境顺序为 `q_e/M`，每个样本权重和为 1。
  即使某环境概率为 0 也生成 M 条，只是其权重为 0。全流程不做环境
  argmax 或 categorical 抽样。相同初始噪声跨环境复用，减少环境间
  均值差异的 Monte Carlo 噪声。
- `residual_samples_full[B,K*M,H,C]` 保存解码尺度的完整残差轨迹；
  旧 `residual_samples[B,K*M,C,H]` 为兼容原接口的内部坐标。
- 预测均值为加权均值；区间为逐 (H,C) 排序后的加权经验 CDF 左逆分位数，
  `inf{x: F(x)>=alpha}`，不将各环境区间/均值简单平均，也不插值或重采样
  为等权样本。均值 MAE/MSE 单独报告；冻结点预测 MAE/MSE 仍与以前完全
  相同的 TSLib 计算路径一致。
- 经验 CRPS 精确计算 `sum_j w_j |x_j-y| - .5 sum_jl w_j w_l |x_j-x_l|`，
  通过排序累积质量计算，不生成二次方的大张量。WIS、PICP、MPIW、
  ProbTS 分位数诊断均用加权分位数。EnergyScore 为完整轨迹的分块
  加权经验全对距离；不会创建 `[B,S,S,H,C]` 张量。
- `U_env=entropy(q)/log(K)`；每个环境的 `U_e_res` 是条件残差样本总体
  方差（`unbiased=False`）在 H,C 上的均值；`U_res=sum(q*U_e_res)`。
  环境间方差由条件残差均值的加权方差得到，`total=within+between`。
  所有诊断均从**同一批**预测轨迹计算，无额外推理或尺度调节，也不读取
  目标。`test_uncertainty.csv` 按测试窗口保存 `sample_id,U_env,U_res,
  q_*,U_res_env_*,between_uncertainty,total_uncertainty,interval_width_95`。

## 运行

只训练 Flow（复用严格冻结的点预测 OOF 导出）：

```bash
python tools/run_fpem.py --backbone iTransformer --dataset ExchangeRate \
  --pred-len 24 --exog off --mode flow --run-id soft_mixture_weighted_v2 \
  --flow-input-dir /path/to/validated_oof_export \
  --flow-family environment_mixture --flow-modes mixture \
  --flow-lrs 0.0001 0.0003 --flow-samples 100 --gpu 0
```

完整 24→24 独立概率实验：

```bash
python tools/run_fpem_colab_short_probability.py \
  --point-protocol identity_entropy --flow-modes environment_mixture \
  --flow-val-samples 16 --flow-test-samples 100 --flow-steps 8 \
  --data-root dataset/all_datasets/exchange_rate \
  --output-dir /content/drive/MyDrive/fpem_soft_weighted_24 --gpu 0
```

一般配置使用 `run_fpem.py --mode probability --point-protocol identity_entropy`
与原 A0 配置（见 identity_entropy_fpem.md）。新 protocol/config/checkpoint
标记 `all_environments_equal_draws_weighted_inverse_cdf_v2`，不会把旧随机
采样的 VAL 选参误认为新选参。旧 Flow state_dict 结构完全一致，可以通过
独立 Flow runner 的 `--checkpoint` + 一致的 OOF 导出进行新分布重评估；
报告明确原模型仍按旧规则选择，不覆盖旧成绩。新严格完整概率 run 使用
新目录，`--resume` 只接受完全匹配的新协议。

注意：`--flow-samples/--flow-test-samples/--samples` 对 `environment_mixture`
表示**每环境 M**，而其他 Flow 仍表示总数。与旧方法固定总计算量比较时，
应选择相同总轨迹数（或另行报告相同 M 时的成本）。

## 复杂度与验证

合成 CPU benchmark（B=2、H=24、C=8、K=3、D=64、M=100、8 ODE 步、
chunk_size=8、2 CPU 线程，3 次计时中位数）：

| 方式 | 网络参数 | 轨迹数 | 采样及区间计算时间 | y_samples 字节 |
|---|---:|---:|---:|---:|
| 原随机环境混合 | 42625 | 100 | 0.628 s | 153600 |
| 新软环境加权 | 42625 | 300 | 2.172 s | 460800 |
| 原随机环境混合（相同总数） | 42625 | 300 | 2.499 s | 460800 |

原未加环境 Embedding 与跨通道混合的基础 Flow 为 42305 参数。
本次没有增加任何可训练参数；相同 M 时 ODE 工作量和保留轨迹数约增 K 倍，
chunking 使单次积分的同时轨迹数不变。加权排序与精确 EnergyScore 仍
有额外计算开销，benchmark 未包含外部概率指标计算，不代表训练吞吐。
本机 GPU 为 PyTorch 不支持的旧 GTX 760，未运行 GPU benchmark，不能将
上述 y_samples 字节误认为实测峰值显存。`tools/benchmark_fpem_soft_mixture.py`
支持 `--device cuda:0` 实测同步时间和 peak extra CUDA allocation。

数值与合成闭环测试覆盖权重低/零情况、加权分位数/CRPS/方差穷举、共享
网络 checkpoint 复载、冻结点预测不变、全 TEST uncertainty CSV、旧
baseline/CR modulation 回归；还成功重载此前 categorical Flow 的合成
checkpoint 进行加权重评估。尚未进行真实数据的准确率或 GPU 峰值显存测量。
区间是未经校准的预测区间，实际 95% 覆盖率需实验检验。
