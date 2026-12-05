# Soft Environment-conditioned Gaussian Prior Flow Matching

本次仅修改概率预测部分。Identity Tensor EIIL、历史 Router、F03、R3、
已经确定的点预测输出、训练协议和历史 checkpoint 均不改变。新方案是
identity_entropy 完整概率入口的默认 Flow：`environment_gaussian_prior`。
旧 `environment_mixture`（每个环境 M 条加权轨迹）与旧 Flow 家族仍可复现，
但不再作为本版本的默认概率预测。

## 1. TRAIN 残差高斯先验

冻结全部点预测模块，实际使用历史 Router 的 q，不使用 EIIL 教师标签。
在相同的数据集评价尺度中构造 `r = truth - frozen_point [N,H,C]`。
对有效的整个 Flow TRAIN 残差库进行两遍 float64 分块统计：

```text
N_e = sum_i q_ie
mu_e = sum_i(q_ie * r_i)/(N_e + 1e-8)
raw_var_e = sum_i(q_ie * (r_i - mu_e)^2)/(N_e + 1e-8)
var_e = max(raw_var_e, variance_floor)
std_e = sqrt(var_e + prior_eps)
```

默认 `variance_floor=1e-6`, `prior_eps=1e-8`。所有正 q 均参与，只有浮点
舍入所需的行归一化，不截断小概率，不进行 argmax。若整段 TRAIN 某环境
完全没有支持（N_e=0），显式报错，不伪造其 Gaussian 先验。
每个环境的均值和方差都是 `[H,C]`，总形状 `[K,H,C]`，仅存对角方差。
使用 float64 分块累计，避免全量 `[N,K,H,C]` 广播或额外复制完整残差库。

严格完整概率入口使用原前向隔离协议：早段 TRAIN 拟合并选择点模型，后段
严格留出的 TRAIN 残差供 Flow 和先验估计；不把样本内拟合误差当作 OOF。
独立 Flow 入口可以使用已有全点系统 time-forward OOF 导出。在合法 TRAIN
残差集上拟合先验一次，所有 LR/epoch 候选复用相同先验。VAL/TEST 均不更新
先验、Router 或点预测。外部导出须通过原组件哈希、时间 cutoffs、purge、
q_source=history_router 和评价尺度校验。归一化采用原 TSLib 的数据尺度；
若外部导出声明 physical，则 checkpoint 也绑定相同单位。Flow 内部 scale
必须严格为 1，避免将已拟合的数据尺度先验再除以历史窗口尺度。

保存：

- `GaussianPriorFlow.state_dict()` 持久 buffer `prior_mean`, `prior_variance`,
  `prior_mass`, `prior_fitted`, `prior_eps`, `prior_train_size`, `prior_units_code`,
  `prior_variance_floor`；它们不是可训练参数。
- 严格完整入口额外保存 `flow/gaussian_prior/gaussian_prior.pt` 与 JSON，
  绑定 A0 SHA、冻结点模型 bundle SHA、TRAIN residual bank SHA 及单位、
  variance floor；TEST 从 checkpoint 加载并核验与先验文件一致。
- 独立 Flow runner 保存 `prior_metadata.json` 和最佳 checkpoint 内的
  先验 buffer，记录 TRAIN 数据与 buffer 的哈希；报告模式直接读取先验，
  不重拟合。

## 2. CFM 训练变化

`EnvironmentGaussianPriorFlow` 继承已有 `EnvironmentMixtureResidualFlow`。
**共享速度场、环境 Embedding、原跨通道混合层、ODE 求解器、步数与损失
权重机制不变。** 唯一学习目标的变化是每个环境的初始噪声：

```text
z0_ie = mu_e + std_e * randn(H,C)
zt_ie = (1-t) * z0_ie + t * r_i
target_velocity_ie = r_i - z0_ie
loss_batch = mean_i sum_e [q_ie * N/(K*(N_e+eps)) * CFM_error_ie]
```

统一优化一个共享网络，训练所有 K 个环境，不新增预测头、高斯估计网络
或可学习残差尺度。q、历史 condition、point、truth、Gaussian buffers
均不接收 Flow 梯度。完整 [H,C] 结构保留，既有速度网络内的张量转置
不改变预测步长或通道对应关系。

## 3. 测试：固定 100 条概率预测轨迹，只有 CRPS

对每个窗口抽取 **100 个** categorical 环境索引（非 argmax），每条轨迹
使用相应环境的对角 Gaussian 初始噪声和同一共享速度网络：

```text
e_s ~ Categorical(q(X)), s=1,...,100
z0_s = mu[e_s] + std[e_s] * randn(H,C)
r_s = ODE(z0_s, h(X), e_s)
y_s = frozen_point + r_s
```

模型返回 `y_samples[B,100,H,C]`、`environment_indices[B,100]`，每条轨迹
同一个环境，包含全部预测步长与变量。环境抽样次数不必整齐等于 `100*q`；
有限样本的随机波动是合法 Monte Carlo，**不是硬环境分类**。同时生成
完整随机流后再分块积分，改变 chunk size 不改变环境或初始噪声序列。
返回 `residual_samples_full[B,100,H,C]` 便于直接读取完整残差。

因为 100 条样本已经从混合分布抽样，直接作为**等权样本**使用原 TSLib
`ForecastMetricAccumulator`，不得再次乘 q。计算

`CRPS = mean_s |Y_s-y| - (1/(2*S*S)) sum_{s,t}|Y_s-Y_t|`, `S=100`。

所有步长、变量和全量 stride-1 TEST 窗口按原 `utils/fpem_evaluation.py`
聚合，保留 frozen point 的 MSE/MAE，另报告样本均值 MSE/MAE。
没有调用 `torch.quantile`、`np.quantile` 或旧 interval evaluator，
不返回/计算 PICP、MPIW、WIS、分位数或区间。VAL 默认可以用较少样本
选 LR/epoch，最终 TEST 硬校验总数 100。可选 `--save-flow-samples`
将 TEST 轨迹分批写入 `test_samples.npy [N,100,H,C]`，默认只返回并
立即用来算 CRPS，节省长期存储。

## 4. 运行

只训练/评价 Flow，复用已通过时间外推校验的冻结点预测导出：

```bash
python tools/run_fpem.py --backbone iTransformer --dataset ExchangeRate \
  --pred-len 24 --exog off --mode flow --run-id gaussian_prior_v1 \
  --flow-input-dir /path/to/validated_oof_export \
  --flow-family environment_gaussian_prior --flow-modes gaussian_prior \
  --flow-samples 100 --flow-val-samples 16 --gpu 0
```

若需直接复载该新 Flow checkpoint 进行仅报告：

```bash
python tools/run_fpem_soft_environment_flow.py --family environment_gaussian_prior \
  --modes gaussian_prior --input-dir /path/to/validated_oof_export \
  --checkpoint /path/to/gaussian_prior/best.pt --output-dir /path/to/replay \
  --samples 100 --device cuda:0
```

沿用完整 24→24 Colab 流程（默认 identity_entropy 即新的 Gaussian Prior）：

```bash
python tools/run_fpem_colab_short_probability.py --point-protocol identity_entropy \
  --flow-modes gaussian_prior --flow-test-samples 100 --flow-val-samples 16 \
  --data-root dataset/all_datasets/exchange_rate \
  --output-dir /content/drive/MyDrive/fpem_gaussian_prior24 --gpu 0
```

其他 Backbone/配置可使用 `tools/run_fpem.py --mode probability --point-protocol
identity_entropy --a0-config /path/to/base_run_config.json --flow-samples 100`。
完整流程依旧是严格时间留出，并可 `--resume`（必须同一新概率协议）。
已有点预测 OOF 数据可仅执行独立 Flow 路径；旧标准 Gaussian checkpoint
不能直接冒充已从环境 Gaussian 训练的新版 Flow。历史 `environment_mixture`
仍可在独立新目录显式运行作为旧消融，不会覆盖现有任何结果。

## 5. 开销和验证

网络参数完全相同。新增固定统计量主要占用 `2*K*H*C` 个浮点数，并有少量
环境质量/单位/Fitted 状态；训练速度场仍评估每 batch 的所有 K 个环境。
先验计算多两遍 CPU TRAIN 扫描（分块，无额外全量缓存），推理总计始终 100
条完整路径。实际 GPU 峰值显存需要受支持的 GPU 上验证。本机旧 GTX 760
不受当前 PyTorch 支持；提供 `tools/benchmark_fpem_gaussian_prior.py`
的 CPU/可选 CUDA 合成 benchmark（分别测训练前后向峰值与采样时间），
以及用于验证实现的 CPU 数值和合成全链路测试。未进行真实数据训练。

最终 CPU 合成 benchmark（B=2, H=24, C=8, K=3, D=64，8 ODE 步，
chunk=8，2 CPU 线程，3 次计时中位数）：

| 方式 | 可训练参数 | 持久 buffer 字节 | 训练前后向 | 总轨迹数 | 仅采样耗时 |
|---|---:|---:|---:|---:|---:|
| 旧标准 Gaussian、100 总轨迹 | 42625 | 8 | 0.008944 s | 100 | 0.760 s |
| 新环境 Gaussian、100 总轨迹 | 42625 | 4665 | 0.008387 s | 100 | 0.715 s |
| 旧标准 Gaussian、每环境 100 | 42625 | 8 | 同上 | 300 | 2.670 s |

此结果只是本机小型张量时延，不能外推真实 GPU 训练吞吐或预测性能；相同
100 条轨迹的输出张量字节均为 153600。固定先验 buffer 新增 4657 字节，
训练的环境维数和速度场激活完全一致，新增每环境初始噪声的临时张量；实际
GPU 峰值显存尚未测得（benchmark JSON 中 CUDA peak 字段为 null）。
结果保存于 `results/environment_gaussian_prior_20261201/cpu_benchmark_final.json`。

74 项相关 CPU 单元/回归测试全部通过：8 项 Gaussian prior 模型和经过校验的
OOF runner 测试，其余覆盖旧 Flow、Identity EIIL、统一点/概率流水线等。
完整合成 24→24 流程亦通过，确认 TEST 保存数组为 `[16,100,24,1]`，
没有任何区间指标；通用真实 loader 的合成数据测试确认返回 CRPS 与原
`empirical_crps` 对保存的 100 条轨迹直接计算完全一致，并且 F03+R3
点预测指标不受 Flow 改造影响。
