# FPEM 短期概率预测

训练矩阵覆盖 ETTh1、ETTh2、ETTm1、ETTm2、Electricity、Solar、Traffic 和 ExchangeRate。ExchangeRate 为 30→30，其余为 24→24。复用 K²VAE 基准的 GluonTS 数据版本、ETT 时间分区和发布代码的滚动起点。按原始单位计算每窗 100 条轨迹的 19 分位归一化 CRPS。标准化空间的经验 CRPS 单独保存，供诊断。

- 主比较采用无外生变量。PatchTST 和 iTransformer 额外运行日历外生变量对照。DLinear 使用标准无外生结构。
- 每个配置独立训练 A0。随后运行原始 EIIL、FOIL 全模型 F03、训练期环境置信度约束的线性 R3，并保留 A0、F03、R3、F03+R3 和 R3trick 的点预测。共享 CFM 在推理时只接收历史条件。
- TRAIN 内设点拟合、点选择和前向 Flow 残差段，交界处隔离完整窗口。公开 VAL 用来选 Flow 学习率和 epoch。公开 TEST 在完成选择后评分。
- 本轮使用 seed 2021。A0 以 Adam 训练，每个 epoch 至多 100 个更新，训练上限 50 轮。F03/R3/Flow 的模型训练预算和 TRAIN 内部切分由各运行的 protocol.json 记录。公开论文的多种子统计继续按来源报告。
- A0 与下游结果分别归档为 A0 或 experiments / 数据集 / pred_长度 / exog_on 或 exog_off / 骨干 / seed / fpem_k2vae_short_20261211。

[ICML 2025 第三方基准表](https://proceedings.mlr.press/v267/wu25w.html) · [公开短期数据与评估配置](https://github.com/decisionintelligence/K2VAE/tree/master/config/stsf)
