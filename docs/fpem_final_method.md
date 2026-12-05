# FPEM 正式方法：完整梯度环境发现、全模型不变学习、可见变化和概率预测

## 默认实现（2026-12-04）

使用 `tools/run_fpem.py` 的 `identity_entropy` 正式协议；名称仅为兼容历史命令，并不意味着 R3 默认使用旧 Shannon 损失。

1. **环境发现**：冻结已选择 A0，从完整未来预测计算逐位置 Identity Tensor EIIL 梯度，仅 TRAIN 发现软 Q，训练并归档历史 Router。详见 [环境发现与归档](final_identity_eiil_environment.md)。
2. **F03，完整模型不变学习**：复制同一最优 A0 checkpoint，包括编码器、Embedding、预测头和状态缓冲。原 A0 和历史 Router 始终冻结。每个 F03 LR/λ 候选均从相同 A0 参数初始化。以完整预测全局 MSE 为主，计算整个预测模型参数的软环境梯度惩罚：

   `R_k = sum_i p_ik MSE_i / (sum_i p_ik + eps)`

   `L_F03 = mean_i MSE_i + lambda_inv * mean_k ||d R_k / d theta_F03||²`

   使用精确二阶自动微分，而不是只对共享线性 Head 求梯度。不参与实际预测图的旧辅助模块不会得到梯度。原 `--f03-scope head` 是历史消融。默认只搜索正的 λ；可显式 `--f03-allow-mse-only` 加入无不变约束的对照。
3. **R3，可见变化学习**：锁定选择后的 F03（单独 R3 时锁定 A0），使用冻结的历史 Router 概率和原线性专家。默认 `--r3-weighting collision`：`Delta=sum_k p_k² delta_k`，平方权重不归一化；直接使用修正后整体预测 MSE，不再使用 Shannon 熵加权或收缩损失。`--r3-weighting concentration` 为无参数的替代方案，见下节。保持 R3trick 和打乱分组历史对照。
4. **Residual Flow**：固定点预测，以合法后段 TRAIN 的真实残差和原始 Router `p` 软权重估计环境条件对角 Gaussian 先验；共享环境条件 Flow Matching 使用该先验，并从预测时由 p 决定的软环境混合分布生成每窗口 100 条完整轨迹。仍按照 TSLib 数据尺度和经验 CRPS 评估。不将 R3 的修正权重当作 Flow 环境概率，不计算置信区间。

Point 模式默认不训练 Flow，用于长程 MSE/MAE；概率模式 `--mode probability` 默认训练 Gaussian Prior Flow，并报告 CRPS。严格概率模式仍使用按时间隔离的前缀 A0 最优 checkpoint，而非冒用全 TRAIN A0 进行 OOF；在此 A0 上初始化完整 F03。

## 全模型安全插值

全模型不是线性预测头，不再使用预测插值解析解。保存该候选实际训练后最佳 epoch 的参数，从 A0 到该状态做参数插值，并以真实前向计算选择集 MSE。默认 alpha 网格为 `0,0.1,0.25,0.5,1`，可通过 `--f03-full-alphas` 配置（始终包含 0 和 1）。Alpha=0 精确恢复原 A0，包括非浮点计数缓冲；浮点参数和状态缓冲一起插值。只有独立选择集证据支持时才采用更新，不保证 TEST 必然改善。所有搜索候选只保留指标，最终选择的状态写入 checkpoint。

因为全模型精确二阶求导显著增加显存，默认 full-F03 batch 大小不超过 8 和配置的 A0/阶段 batch。低显存情况可显式 `--f03-full-batch-size 1` 或 `2`，不缩减模型或梯度目标。较新的 PyTorch 在二阶训练阶段使用支持 double-backward 的 math attention。全模型不保存 A0 的大规模 H 特征缓存，F03 的冻结预测按批写入临时 mmap，阶段结束后自动清理；正式测试 F03/F03+R3 直接调用已选 F03，无需再执行 A0 编码器。

## R3 权重选择

| `--r3-weighting` | 权重 | 均匀 p | 损失 |
|---|---|---|---|
| `collision`（默认） | `w_k=p_k²` | 总修正权重 `1/K` | 整体预测 MSE |
| `concentration`（可选） | `C(p)=(K*sum p_k²-1)/(K-1)`, `w_k=C(p)*p_k` | 总修正权重严格 0 | 整体预测 MSE |
| `entropy`（历史消融） | `w_k=p_k` | 总修正权重 1 | 原熵加权预测与收缩项 |

两种新方法都不增加参数或损失超参数，权重不再归一化；所有环境仍使用原始 p 构造 Gaussian Prior Flow。集中度按照实际 K 计算，数值上限制到 [0,1]，均匀概率和 one-hot 的边界分别精确等于 0、1。Shannon 熵可以保留作为诊断，但不用于新分支修正或优化。

## 组合归档及使用方式

既有 A0、环境资产保持原目录：

```text
artifact_registry/
  A0/<dataset>/pred_<T>/<exog>/<backbone>/seed_<S>/<run_id>/
  environments/<dataset>/pred_<T>/<exog>/<backbone>/seed_<S>/<config_hash>/
  experiments/<dataset>/pred_<T>/<exog>/<backbone>/seed_<S>/<run_id>/
      A0/
      F03/
      R3/
      F03+R3/
      R3trick/
      shuffle/
      Flow/            # A0 + Flow
      F03+Flow/
      R3+Flow/
      F03+R3+Flow/
```

上述是可选组合，不意味着单次运行必须生成全部目录。具体 scope、R3 weighting、Flow 先验、A0 SHA 和环境资产引用均写入运行配置或选择信息；使用不同 run_id 区分实验版本，不覆盖历史 checkpoint。旧的 `F03+R3_forward_entropy` 等目录仍可显式只读回放。

默认点预测：

```bash
python tools/run_fpem.py --backbone PatchTST --dataset ETTh1 --pred-len 96 \
  --run-id final_point --variants A0 F03 R3 F03+R3 R3trick shuffle --gpu 0
```

集中度替代方案只需增加 `--r3-weighting concentration`。对照 Head-only 增加 `--f03-scope head`。

默认完整概率预测：

```bash
python tools/run_fpem.py --backbone iTransformer --dataset ExchangeRate --pred-len 24 \
  --mode probability --a0-config /path/to/a0_config.json --run-id final_probability --gpu 0
```

通过 `--flow-anchor A0|F03|R3|F03+R3` 单独选择 Flow 的固定点预测锚点，归档对应组合。默认 `F03+R3`。点预测和 Flow 参数训练/选择独立，Flow 不反向更新 A0、F03、Router 或 R3。旧外部 OOF 导出需要明确匹配其预测结构与权重模式，不能冒充新方法；新完整系统优先使用严格概率入口。

本设计只通过本地合成 CPU 测试验证接口、算式和 checkpoint 回放：54 项合并回归通过，随后对全模型、mmap、三种 R3 权重和两种概率入口的 19 项关键测试复测通过。三个 Backbone 有/无外生变量的完整二阶反向及冻结预测均已测试，四种概率锚点均已实际跑通合成数据。未启动真实数据实验，不据此声称真实实验增益或 GPU 峰值显存。
