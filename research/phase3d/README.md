# Phase3D复现入口

本目录是有限预算探索，不是已获批准的完整论文训练。先读TRAINING_PROTOCOL、EVALUATION_PLAN、D2_PROTOCOL和D2_STOP_DECISION。原Phase2/3A/3B/3C证据不覆盖，不重跑。私有原始运行在results/phase3d，默认Git忽略；原始底座模型和公开数据缓存按各provenance指纹在运行机器复用，不提交模型/密钥/连接配置。

统一环境为既有FP32 CUDA/Triton验收环境。CPU准备需要datasets、transformers；GPU执行需要已验收mamba_ssm/causal-conv1d及src/ssd_precision_cuda.py。不要为了复现而直接替换现有环境库或旧仓库。关键进程变量：

```bash
export PYTHONPATH=src
export TRITON_F32_DEFAULT=ieee
export STATE_DEBT_SCAN_PRECISION=fp64_cumsum
```

主要命令（从项目根目录）：

```bash
.venv/bin/python research/phase3d/prepare_data.py
.venv/bin/python research/phase3d/prepare_tasks.py
.venv/bin/python research/phase3d/gate.py --output results/phase3d/gate-v5
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3d/jobs-d1.json --log-dir results/phase3d/queue-d1
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3d/jobs-widths.json --log-dir results/phase3d/queue-widths
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3d/jobs-quality.json --log-dir results/phase3d/queue-final
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3d/jobs-corrected-performance.json --log-dir results/phase3d/queue-corrected-performance
```

以上是入口说明，历史具体执行顺序/源码以原provenance中的Git与command为准，不以当前代码重写历史。队列对已有seal跳过；新输出目录禁止覆盖。训练/性能resume仅允许相同原始Git、配置、数据、模型和执行库，完成条件不一致时使用新的目录并保留原记录。不要重新启动已有完整seal的实验。

D1 Gate最初的v1–v4失败保留；v5限定真实LM局部VJP成功，不代表随机压力测试也通过。performance-v1因包含诊断驻留而主动停止，主结果仅用v2。jobs-final含历史v1入口，保留溯源，不能替代修正后的jobs-corrected-performance。

functional_schedule/train_schedule/evaluate_schedule与jobs-d2为**未执行训练的准备接口**。新的functional-gate-v1全模型跨块梯度失败，训练入口会拒绝缺少成功summary的状态。不要删除断言、放宽容限或把局部FP64诊断通过当作原失败已消失。config-long/jobs-long亦只是事前备选，本轮未触发。

最终CPU分析入口：

```bash
.venv/bin/python research/phase3d/analyze.py --evaluation results/phase3d/eval-test-v1 --performance results/phase3d/performance-v2 --output research/phase3d/analysis.json
.venv/bin/python research/phase3d/plot.py
```

verify_evidence.py从每次记录的Git重建包括research/在内的所有已跟踪artifact，模型/数据/库仍核对实际SHA。失败partial没有补造原seal；failure_ledger.py只在所有作业退出后封存事后文件清单，其作用是保留失败，不是改成成功。同步采用快进Git bundle与增量私有文件复制，先检查冲突和SHA，禁止公开仓库覆盖私有证据。本阶段不push。

收尾配置防误用：gate.py和train_static.py支持--config；其他入口读取明确的canonical config。config.model现在显式传给模型加载器，训练还校验gate_run（默认gate-v5）的模型身份；评价核对checkpoint的模型、rank、alpha与原Head映射。更换370M/数据/预算须先建立对应新gate和输出目录，不能复用130M的PASS。当前验收与结果仍仅130M；这些分派/拒绝检查不构成370M或新设备验收。训练/主性能只支持已验收CUDA路径，不宣称CPU/Metal后端。
