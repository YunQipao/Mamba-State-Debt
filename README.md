# Mamba-State-Debt — Phase 2

最新阶段（2026-12-04）：[Phase 3C 研究调整与实际探索](research/phase3c/EXPLORATION_RESULTS.md)。新增多batch/精度门禁、等优化CUDA Graph、后缀精确scan、动态恢复成本、Random对照和少量自由生成。旧阶段结论按历史保留；本轮推荐先核查训练模型的跨前史缓存兼容边界，未启动下一阶段或训练。数值失败与质量反例一并公开，不宣称同质量端到端加速。

阶段材料：[研究问题](research/phase3c/RESEARCH_PIVOT.md) · [文献核查](research/phase3c/LITERATURE_UPDATE.md) · [七个候选](research/phase3c/DERIVED_IDEAS.md) · [性能边界](research/phase3c/EFFICIENCY_BOUNDARY.md) · [下一轮方案](research/phase3c/NEXT_RESEARCH_PLAN.md)。

复现Phase 3C时，继承下述验收环境、已下载权重和原始数据manifest，在项目根目录运行：

```bash
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3c/jobs-efficiency.json --log-dir results/phase3c/queue-efficiency
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3c/jobs-diagnostics.json --log-dir results/phase3c/queue-diagnostics
.venv/bin/python scripts/run_phase3b0_jobs.py --jobs research/phase3c/jobs-followup.json --log-dir results/phase3c/queue-followup
python3 research/phase3c/storage_simulation.py
python3 research/phase3c/analyze.py
python3 research/phase3c/plot.py
```

按顺序运行，已seal队列项会跳过；失败门禁保留原始记录。`analyze.py`需要继承Phase4R原始证据及完整私有执行历史，用于严格重建运行时源码；纯公开副本可查看`docs/phase3c/evidence/`的精确gzip指标和source-map，不能假称具备私有原始环境。原始模型、输入数据与机器日志不进公开Git。同步采用独立私有bundle和追加raw目录，已有文件必须先比SHA256；公开仓库只接收审查后的内容，不用于覆盖完整私有项目。


本阶段只建立基线和 benchmark，不实现 IDEAS.md 新方法，不执行 State Debt 核心假设实验。初次交付为 **PARTIAL**；本轮严格复核后的最新判定见 `results/public/review/phase3_entry_verdict.json` 及 `PHASE2_REVIEW_REPORT.md`。原4,070条正式质量记录保留；已补充28,672条独立记忆任务记录及数值/梯度/来源审计，旧Git字段缺陷仍保留。完整基线、比较限制、失败与阶段状态见 BASELINES.md 和 `results/public/STAGE2_REPORT.md`；代码来源与修复见 docs/CODE_AUDIT.md。

## 环境

运行平台 Linux / CUDA / A100。以系统 NVIDIA PyTorch2.7.0a0+nv25.3为基础创建**项目独立**虚拟环境；不修改旧仓库、共享权重或其他项目。安装命令须匹配Python、Torch ABI和CUDA，不可在其他机器盲用二进制wheel。

```bash
python -m venv --system-site-packages .venv
.venv/bin/pip install --no-deps --no-build-isolation mamba-ssm==2.3.2.post1 causal-conv1d==1.6.0
.venv/bin/pip install transformers==4.57.3 datasets==4.4.1 huggingface-hub==0.36.0 einops==0.8.1
.venv/bin/pip install --no-deps triton==3.3.1 pyarrow==21.0.0
export PYTHONPATH=src
export TRITON_F32_DEFAULT=ieee
export STATE_DEBT_SCAN_PRECISION=fp64_cumsum
```

这是经测试的**Mamba2路径**锁定配置，不是完整Mamba3依赖环境。mamba-ssm当前metadata要求triton>=3.5和tilelang0.1.8，当前只调用已验收Mamba2，完整package `pip check`不能作为通过宣称；必须保留该限制。若以后升级依赖，重新验收而非默认继承数值结论。PyTorch关闭TF32不等于关闭Triton TF32，IEEE环境变量是必要条件。

下载与校验：先运行 `PYTHONPATH=src .venv/bin/python scripts/download_assets.py --matmamba-source`（需要联网；机器私有代理与SSH信息不写入仓库）。然后运行prepare_data生成固定输入。离线复核已下载权重、tokenizer及所用官方/端口源码：`PYTHONPATH=src .venv/bin/python scripts/download_assets.py --verify-only`。

官方代码、数据和模型位于被Git忽略的 `third_party/`、`assets/`。锁定的官方revision见结果manifest；下载后计算文件SHA256。MatMamba额外使用官方仓库commit `3233d4c7e7652ec13f203eb7b03f339c181660f6`，解包到 `third_party/MatMamba`，未经修改的模型源文件；入口绕过vision依赖，不安装timm。ReplaySSM kernel组件端口已带Apache-2.0版权及独立许可。

## 运行顺序

所有路径均相对项目根目录。首先核查GPU空闲及资源，不能与其他项目竞争跑正式计时。

```bash
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python tests/cuda_gate.py --config configs/gate-precision.json --output results/private/gate
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python tests/model_gate.py --model mamba2-130m --chunk-size 256 --output results/private/model-gate-130
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python tests/model_gate.py --model mamba2-370m --chunk-size 256 --output results/private/model-gate-370
PYTHONPATH=src .venv/bin/python scripts/prepare_data.py
PYTHONPATH=src .venv/bin/python tests/metrics_data.py --output results/private/data-check.json
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python src/benchmark.py --model mamba2-130m --smoke --output results/private/smoke-130
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python tests/full_competence.py --model mamba2-130m --output results/private/full-competence-130.json
```

通过门禁与Full能力检查后才运行 configs/benchmark.json 既定子集：

```bash
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python src/benchmark.py --config configs/benchmark.json --model mamba2-130m --output results/private/benchmark-130
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python src/benchmark.py --config configs/benchmark.json --model mamba2-370m --output results/private/benchmark-370
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python tests/replay_gate.py --output results/private/replay-gate
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python tests/known_mechanisms.py --output results/private/known-mechanisms
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python src/matmamba_eval.py --model MatMamba-LM-130M-FineWeb --output results/private/matmamba-130
PYTHONPATH=src TRITON_F32_DEFAULT=ieee .venv/bin/python src/matmamba_eval.py --model MatMamba-LM-370M-FineWeb --output results/private/matmamba-370
```

`cuda_gate.py`同一输出目录可续跑已记录用例，要求配置一致；其他实验使用新目录保留失败。benchmark.py可用--resume跳过已完成样例与校准，只补未完成质量和计时；不能向已有JSONL重复追加相同样例。不得把中断/报错/未完成当成已通过。命令会保存config哈希、Git commit、dirty状态、源码哈希、包版本；运行时应优先使用干净的已提交代码。数据/权重revision独立保存，模型/设备/数据/预算/统计窗口由配置或明确命令参数指定。

## 输出与公平性

- `src/`可复用适配器、分配与评估；`tests/`原生CUDA正负例和独立接口检查；`configs/`冻结的实验协议。
- `results/private/`保存完整失败、机器信息、provenance及原始运行日志，不进入公开Git；`results/public/`仅放经审查的原始指标与摘要、匿名化配置/数据指纹。
- WikiText校准train、验证validation、测试test；近重复和预训练污染未被完全排除，不声称“零数据泄漏”覆盖预训练全生命周期。
- 两种tokenizer的PPL独立报告。Teacher forcing、任务准确率、自由生成分开。缓存字节是实际tensor numel×element_size；Python元数据、allocator、临时激活另外报告，不能将逻辑mask当显存节省。
- MatMamba是官方checkpoint固定tier推理复现；ReplaySSM是官方kernel的独立API端口；Freeze等是机制适配；CHASE官方训练模型未复现。任何部分都不宣传为完整论文复现。

## 同步与公开提交

本机指定项目与服务器项目仅同步本项目源文件、配置、文档和结果，历史文件保留；模型权重/下载缓存按manifest可重新取得，不提交Git。服务器无rsync时可将源代码打tar包，使用本地SSH配置上传，使用 `tar --no-same-owner --no-same-permissions -xzf` 解包到新项目，防止macOS UID导致Git拒绝读取；传输凭证、机器地址与私钥路径均不写入公开命令示例。禁止使用`--delete`覆盖历史，禁止旧仓库push或force push。

公开前审查 `git diff --cached`、文件大小、敏感内容及.gitignore。当前只制作新仓库本地提交；公开push需用户审核和明确授权。阶段完成后停止，不自动进入第三阶段。

最终验收与正式结果采用 `chunk_size=256`、`TRITON_F32_DEFAULT=ieee`、`STATE_DEBT_SCAN_PRECISION=fp64_cumsum`。这是项目进程内的原生Triton数值补丁，非完全未修改的官方kernel；官方单Token CUDA更新未改。chunk16仅是保留的失败诊断，不能作为充分修复。正式阈值保持原逐元素allclose、相对L2和补充max归一化上限，未放宽通过。详见BASELINES与docs/scan_precision.patch。

`configs/benchmark.json`控制模型、CUDA设备、数据/manifest、dtype、任务、预算、种子和统计窗口；`--smoke`/`--resume`选择能力或续跑模式。`configs/matmamba.json`提供相同的官方checkpoint固定tier配置入口（`--config`）；CUDA组件回归测试使用固定fixture和CLI参数，不支持CPU替代。更改数据或precision必须重新门禁并冻结manifest，不能复用既有结果标签。

来源记录限制：既有运行原始Git commit为空、dirty=False因Git所有权错误无效。原文件保留；`results/public/provenance_addendum.json`逐源码SHA256与历史commit核对，给出可复现的canonical commit，不能证明原运行HEAD/dirty状态。后续入口在Git查询失败时立即报错。该问题计入PARTIAL，不把原始记录追溯伪装为完整。

公开历史安全审查对一处旧导出脚本的服务器项目路径做了未发布历史清理；原始全部提交保存在 `results/private/pre-public-history.bundle`，映射在同目录。canonical来源补充已对清理后的历史重新核验29/29。没有向任何远端推送或force push；私有证据不能提交公开Git。

## 第二阶段严格复核与独立召回（2026-12-03）

旧阶段的PARTIAL记录保留为历史结论；本轮补充证据与重新判定见 `results/public/review/PHASE2_REVIEW_REPORT.md`（只在最终独立审计完成后生成）。准入规则见 `docs/PHASE3_ENTRY_CRITERIA.md`，补丁、来源和任务细节分别见 `docs/NUMERICS_REVIEW.md`、`docs/PROVENANCE_REVIEW.md`、`docs/RECALL_REVIEW_PROTOCOL.md`。仍不进入第三阶段，不push。

本轮使用 `review_provenance.capture` schema2；旧 `runtime.provenance` 只保留作历史兼容，不能将旧记录器的字段缺陷追溯修复。新实验应先提交干净关键源码，显式绑定消费数据、模型与tokenizer文件，完成后seal；源代码AST审计以 `docs/precision_source_manifest.json` 锁定的官方两文件为输入。

复核入口为 `tests/precision_review.py`（forward/gradient）、`tests/model_precision_review.py`（真实模型长cache/成本）、`tests/calibration_precision_review.py`（真实完整mixer FP64 VJP/新校准）。生成及数据审计依次使用 `scripts/prepare_recall_review.py`、`tests/recall_data_review.py`；只在Validation Full能力筛选后运行 `scripts/select_recall_review.py`，冻结selection再生成Test。已有数据/结果目录禁止覆盖，正式复验应采用独立版本目录；不要为重现报告重新选择Test难度。

`src/recall_review.py` 支持 `--config`、`--mode validation/test`、`--model`、`--selection`、`--calibration-file`、`--gradient-gate`、`--output` 和 `--resume`。原子journal逐行续跑要求相同实际Git、关键源码、协议和输入；resume命令选项如实保存，协议hash另排除调度标志。资源等待控制器 `scripts/run_review_queue.py` 要求GPU持续空闲30秒，其他任务出现时自己的子进程退出并保留已完成样例。不得同时启动两个相同输出目录的writer。

最终CPU独立审计示例（不重新执行GPU实验）：

```bash
.venv/bin/python scripts/audit_recall_results.py --runs results/private/recall-test-130-v1 results/private/recall-test-370-v1 --output results/private/recall-final-audit.json
.venv/bin/python scripts/verify_review_run.py results/private/recall-test-130-v1 results/private/recall-test-370-v1 --output results/private/recall-test-provenance-verification.json
```

全部完整前置run也必须通过verifier。公开导出使用 `scripts/export_review_evidence.py`，保留原JSON与seal，raw仅gzip并记录未压缩SHA；未完成run明确不算PASS。原始journal、stderr和失败日志留在private审查包，权重与大型原始数据不进入公开Git。最终公开安全检查使用 `scripts/audit_public.py`；这不执行push。

## Phase 3B-0

[冻结协议](PHASE3B0_PROTOCOL.md)、[结果](PHASE3B0_RESULTS.md)、[可恢复性](RECOVERABILITY_ANALYSIS.md)与[实测成本](COST_ANALYSIS.md)记录独立确认和机制诊断。原始逐样本结果、性能 trace、失败、输入和 seal 独立同步至被忽略的 `results/phase3b0/`。分析不会修改封存的上游结果。

使用私有证据中的实际命令和记录的代码提交复现实验。确认配置、输入及前置封存同时受 `configs/phase3b0-confirmation-lock.json` 约束。复验使用独立目录，禁止覆盖原始记录。在 CUDA 节点执行 `scripts/run_phase3b0_jobs.py` 时，正式队列逐项检查空闲与已完成输出。Resume 只允许原提交、源码及数据一致。分块 SSD 路径的精度需先以原生逐 token 路径验收。稳态 decode 仍为单 token。

已有完整证据时，可在 CPU 节点重算统计与绘图。以下命令需 NumPy、Matplotlib，路径以仓库根为基准。

```bash
python scripts/analyze_phase3b0.py \
  --runs results/phase3b0/{pilot-130-v1,pilot-370-v1,confirmation-130m-v1,confirmation-370m-v1,diagnostics-130m-v1,diagnostics-370m-v1} \
  --cost results/phase3b0/{cost-pilot-130m,cost-pilot-370m,cost-formal-130m,cost-formal-370m} \
  --output results/phase3b0/reproduced-analysis
python scripts/summarize_phase3b0.py \
  --analysis results/phase3b0/reproduced-analysis/summary.json \
  --output results/phase3b0/reproduced-summary
```

Phase 3B-0 发布需单独审核。研究结论基于冻结模型干预，端到端时间以实测为准。

## Phase 3D：有限预算质量补偿与兼容性验收

本轮状态为PARTIAL：六个130M小预算训练有效恢复部分NLL，但83%独立质量/记忆未达到可用条件；D2跨块梯度门禁失败，未启动多宽切换训练或新兼容损失。静态batch16速度收益不能当作同质量动态收益。

七份阶段报告与复现入口在[research/phase3d](research/phase3d/README.md)，主要阅读[质量结果](research/phase3d/QUALITY_RECOVERY_RESULTS.md)、[资源表](research/phase3d/RESOURCE_PARETO.md)、[状态兼容](research/phase3d/STATE_COMPATIBILITY.md)和[下一步取舍](research/phase3d/NEXT_RESEARCH_PLAN.md)。原始失败、checkpoint与机器资料保留在Git忽略的私有results/phase3d，不以完整性PASS替代科学门禁。按本轮指令仅本地提交与同步，不push，不自动进入完整论文实验。

发布补充：阶段结束后用户另行授权push，现公开经审查的Phase3D子集。[发布说明及证据核验](docs/phase3d/PUBLICATION.md)列出范围、原执行版本映射与复现限制；此前“不push”记录属于原阶段快照，科学判定与停止条件不变。

## Phase 3E：记忆、结构选择与共享执行

本轮总体PARTIAL。此前Phase3D主要为统一Gradient宽度，未使用Anchor；本轮补齐等480Heads的Anchor/记忆/联合与状态轴机制基线、独立128召回族、2×2静态训练及真实storage别名审计。结构与普通记忆任务训练均有效，但新结构未在强混合基线上提高主召回，窄模型语言质量仍未达标；共享参数减少副本，实际窄请求更慢。动态梯度与BF16窄门禁仍BLOCKED。

从[阶段入口](research/phase3e/README.md)阅读冻结协议、八份报告、图表与完整来源说明。原始证据及Adapter在被忽略的results/phase3e，PTB原文在被忽略的assets；不进入公开Git。本轮只同步与本地提交，不push，不自动进入完整论文实验。

## Phase 3F: functional boundaries and multiple compression axes

The bounded study is in `research/phase3f/`. Start with `PROTOCOL.md` and `CONFIRMATION_LOCK.json`, then `QUALITY_CLOSURE.md`, `STRUCTURE_TRAINING_BOUNDARY.md`, `CAUSAL_MEMORY_ANALYSIS.md`, `MULTI_AXIS_RESULTS.md`, `SHARED_EXECUTION_VALIDATION.md`, and `NEXT_RESEARCH_PLAN.md`. `LITERATURE_UPDATE.md` records existing mechanisms and novelty risks. The study stops for review; it does not authorize full-paper experiments.

The public release contains exact mapped source revisions, aggregate statistics and scientific figures, not model/Adapter weights, raw copyrighted text, private operational history or machine logs. Original source identities and success/failure seals remain in the private project. `docs/phase3f/source-map.json` in the public export maps execution commits to public source history. The per-file export check and private original-evidence audit are distinct from numerical and scientific acceptance.

The accepted evaluation scope is Mamba2-130M, FP32. BF16 narrow, full-chain cross-block gradients and the newly rejected Shared83% path remain blocked. No relaxed tolerance, substituted random seed or old timing fills those gaps. Existing Full/Packed optimization applies equally to Full and narrow comparisons. Static untrained timing is never combined with another trained mapping's quality to claim a deployable point.

## Phase 3G — bounded state-axis study

See [stage summary](research/phase3g/RESULTS_SUMMARY.md), [frozen protocol](research/phase3g/PROTOCOL.md), [source qualifications](research/phase3g/README.md), and [next research decision](research/phase3g/NEXT_RESEARCH_PLAN.md). State compression preserves language much better than ordinary Head pruning at similar cache bytes, but does not establish joint functionality or real end-to-end gains. Original source auditing reports PASS_WITH_QUARANTINE with one excluded auxiliary run; failed audit/results stay private and unchanged. No next full-paper phase is authorized.

### Phase 3H: computation paths, recurrent capacity, and historical loss

The private-stage review starts at [Phase 3H summary](research/phase3h/RESULTS_SUMMARY.md). It contains the frozen protocol, new two-model path controls, independent memory counterexamples, compact nonuniform state validation, actual FP32/Eager/Graph resource comparisons and branch-specific stop decisions. Raw successes, rejected inputs and ended partials remain private under `results/phase3h/`; models and reference-source assets remain excluded from Git. This stage authorizes local commits and verified Mac/server synchronization only: **no push and no automatic full-paper experiments**.

Phase3H publication follow-up: the owner subsequently authorized this public export. The original no-push statements remain historical; this release contains reviewed code, reports and aggregate metadata, while private evidence stays private. See [publication scope and source mapping](docs/phase3h/PUBLICATION.md). No further experiments were started.

## Phase 3I — quality-matched mechanism and publication decision

Read [the evidence guide](research/phase3i/README.md), [quality-matched results](research/phase3i/QUALITY_MATCHED_TRAJECTORY_RESULTS.md), [error/prediction boundary](research/phase3i/ERROR_PROPAGATION_ANALYSIS.md), [functional limits](research/phase3i/FUNCTIONAL_VALIDATION.md) and [paper decision](research/phase3i/PAPER_FEASIBILITY.md).160 new documents passed numerical gates, but neither primary pair met the frozen practical future-effect standard, and mechanistic features failed the strongest-reference increment. The current strong independent-paper/new-algorithm route is **NO-GO**; earlier historical dependence remains a valid bounded observation.370M and the larger memory Confirmation bank were not executed under the stop rule. No push or subsequent full-paper experiments are authorized. Private raw evidence, unused banks, all seals and Mac/server synchronization receipts remain excluded from Git.

### Phase 3I publication

The [authorized public release](docs/phase3i/PUBLICATION.md) follows the closed private stage. It includes exact mapped source history, reports, figures, aggregate-only evidence and source/environment fingerprints. Earlier no-push statements remain historical execution constraints. Raw inputs, predictions, model assets and private operational/synchronization records stay private. Publication does not start a subsequent experiment phase.

## Evidence-driven research redesign

See [research decisions](research/evidence-driven-redesign/RESEARCH_DECISION.md), [actual pilots](research/evidence-driven-redesign/PILOT_EXPERIMENTS.md), and [next plan](research/evidence-driven-redesign/NEXT_RESEARCH_PLAN.md). Prior statistical outcomes are preserved. B paused-branch storage and C functional recovery cost are conditional research priorities, not established new algorithms. INT8/Offload controls have no results due external GPU contention; numerical rejects and workload limits are explicit. Source revision mapping is in docs/evidence-driven-redesign. Raw private evidence/models are excluded. No full-paper experiments are started by this release.
