# 旧二维 EIIL 的显式隔离

唯一正式软环境发现入口为 `tools/run_fpem.py --point-protocol identity_entropy`（短期专用 runner 同协议）。
正式入口使用 `identity_tensor_eiil.py` 的完整输出梯度；旧 `PredictiveConflictEnvironment`
按 scale/bias 两个全局参数压缩梯度，不能作为正式环境教师。

## 防止旧方法被误用

`models/predictive_env/eiil_environment.py` 的 `require_legacy_eiil` 默认拒绝调用旧发现类。
仅复现历史实验时才设置 Linux `export FPEM_ALLOW_LEGACY_EIIL=1` 或 PowerShell
`$env:FPEM_ALLOW_LEGACY_EIIL='1'`。旧 Python 单测另可显式传 `allow_legacy=True`。
正常正式训练请勿设置该选项。

除了发现类的防护，旧缓存读取/拟合的 `tools/fpem_tslib_data.py:teacher_from_train`、
`tools/run_fpem_eiil3.py:valid_teacher/get_data/fit_router` 和旧 `fpem_ablation_stages.py:run_stages`
也需要显式 opt-in；旧版缓存存在时同样不能绕过防护。
历史 A0 单独训练、正式 F03 复用的 `fit_head` 数值优化函数、现有 checkpoint 的纯预测模型
构造和旧 checkpoint 回放不被阻断，也没有重复运行环境发现。

以下旧入口在执行时显式拒绝默认训练，避免缓存命中后静默沿用旧 Q：

- `run_fpem_eiil3.py`, `run_fpem_eiil3_safe_full.py`, `run_fpem_eiil3_sequential.py`, `run_fpem_eiil3_mse_priority.py`
- `run_fpem_eiil3_exog.py`, `run_fpem_eiil3_exog_joint.py`, `run_fpem_token_eiil3_full.py`
- `run_fpem_eiil3_r3_then_f03.py`, `run_fpem_eiil3_r3_input_ablation.py`, `run_fpem_f03_safe.py`
- `run_fpem_eiil3_cosa.py`, `run_fpem_eiil3_flow.py`, `prepare_fpem_eiil3_features.py`
- `run_predictive_env_iv_patchtst.py`（仅非 A0 旧分解训练；A0 / reference-only 保留）。

其余直接使用旧发现类的历史研究/诊断通过构造函数统一阻断旧环境发现：
`run_fpem_head_comparison.py`, `run_fpem_f03_r3_invariance.py`,
`run_fpem_prototype_invariant_search.py`, `run_fpem_prototype_fusion.py`,
`run_fpem_predictive_memory.py`, `run_fpem_s4_losswise.py`,
`run_fpem_shared_factorization.py`, `run_fpem_shared_factorization_g1r3.py`,
`run_fpem_shared_factor_synthetic.py`, `visualize_environment_representations.py`。
旧实验及其结果未删除，也未将它们的研究定义改成新方法。

`PatchTST_PredictiveEnvIV.py` 模型自身不计算 EIIL 教师标签；普通 `run.py`/TSLib A0 路径
不调用旧 EIIL，正式 runner 仍可用该模型提取冻结 A0 按标准尺度的完整预测与历史键。
