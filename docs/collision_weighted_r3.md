# Collision-weighted R3（可选）

最新正式默认已采用 collision；新增 `--r3-weighting concentration` 作为替代方案。当前完整训练与目录规范见 [FPEM 正式方法](fpem_final_method.md)。

原 Identity-EIIL、历史 Router、F03、线性/tanh 环境专家保持不变。
启用 `--point-protocol identity_entropy --r3-weighting collision` 后，R3 在训练及推理均使用

`Delta = sum_k q_k^2 * delta_k`，**不归一化平方权重**。

总修正质量为 `C(q)=sum_k q_k^2`，即两次独立环境抽样一致的概率；
未修正质量 `1-C(q)` 对应保留不变预测。K=3 均匀分布时总修正权重为 1/3，
而 one-hot 时为 1。二阶 Rényi 熵为 `-log(C(q))`。
新分支仅用整体预测 MSE 训练平方加权的 R3，不再额外乘 Shannon 熵门控或使用旧熵正则。
因此无新增参数，使用原 R3 学习率搜索和 epoch 0 回退。原 `entropy` 方案及旧 checkpoint
的线性 q 融合和熵损失保持不变。平方权重只用于可见修正，并未改变 Router 概率或 F03。

```bash
python tools/run_fpem.py --backbone PatchTST --dataset ETTh1 --pred-len 96 \
  --point-protocol identity_entropy --r3-weighting collision --run-id collision_v1 \
  --variants A0 F03 R3 F03+R3 R3trick shuffle --gpu 0
```

短程概率实验同样使用该选项（Gaussian prior Flow 仍使用原始归一化 q，
不是 q²）；Flow 锚点及训练残差为 `Y - (Y_inv + sum(q²*delta))`。
100 条概率轨迹仍从原始 q 对应的环境混合分布采样，计算 CRPS。
新的点预测权重需要重新拟合其对应的 Flow 残差高斯先验和 Flow，不能沿用旧点锚点的概率权重。
R3 weighting 规则随 checkpoint 保存；旧 checkpoint 缺失该字段时仍按旧规则加载。

这是结构性收缩，不等同于证明专家修正必然可靠，也不保证最终 TEST MSE 改善。
