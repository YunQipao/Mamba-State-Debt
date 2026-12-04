# Phase 4R research redesign

按 FINDINGS → LITERATURE → IDEAS → PILOT_RESULTS → RESEARCH_PLAN 阅读。PROTOCOL.md 与 configs/pilot.json 在结果之前提交；原始证据位于被忽略的 results/redesign，包含 token、权重来源、命令、Git SHA、执行补丁和 seal。公开目录只保存代码、汇总和文献定位。当前禁止 push。

单卡、原 FP32 环境、经过独占保护的串行运行：

```bash
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research-redesign/configs/jobs.json --log-dir results/redesign/queue
PYTHONPATH=src .venv/bin/python scripts/verify_review_run.py results/redesign/ab-130m results/redesign/ab-370m results/redesign/storage-130m results/redesign/storage-370m --output results/redesign/final-verification.json
python3 research-redesign/src/analyze.py
python3 research-redesign/src/plot.py
```

队列会跳过已有 seal 的成功目录。失败目录和日志保留，不能覆盖。文档是过去看过的工程数据，本轮4+8划分不构成新的确认集。试跑并非服务吞吐评价。依赖源码来自本项目已审核的 packed CUDA 路径，新增脚本仅组织分配、分区和既有恢复原语，没有新恢复网络或调度算法。
