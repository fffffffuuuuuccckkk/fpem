# Model artifact storage

用户指定后续 A0、全量搜索、消融实验统一使用本服务器的
`/data/OuXiaoyu/Time-Series-Library-FPEM/results/artifact_registry/`。
读取和保存规范见仓库根目录 `ARTIFACT_STORAGE.md`。
新建或修改实验启动器时遵守该规范；不要为迁移而中断既有运行。
使用精确 checkpoint 哈希绑定 A0 与下游头，不能混用不同外生变量、种子、预测长度或来源。
已归档权重是不可变资产，禁止原地覆盖；新增结果写新的 run_id。
