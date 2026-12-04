# Mamba-State-Debt

本仓库发布 Mamba2 固定宽度基线、原生 CUDA 正确性测试和独立记忆召回基准。第二阶段复核在 A100、Mamba2-130M/370M、FP32、batch1 和已验收数值补丁范围内判定为 **READY**。实验范围、限制和核验结果见 [复核报告](results/public/review/PHASE2_REVIEW_REPORT.md)。基线登记和来源分别见 [BASELINES.md](BASELINES.md) 与 [源码审计](docs/CODE_AUDIT.md)。

## Phase 3A：动态宽度与状态恢复

动态宽度的原生 CUDA 验收通过 20/20。对 130M 和 370M 的冻结确认中，恢复后的独立停更效应为 **H1 PARTIAL**，局部精确重放与 Full 轨迹的质量差异为 **H2 SUPPORTED**。结论限于确认协议中的模型、宽度与恢复窗口。

- [Phase 3A 完整结果](PHASE3A_RESULTS.md)
- [实验协议和确认配置](PHASE3A_PROTOCOL.md)
- [主次效应和配对区间](docs/phase3a/effects.csv)
- [验收和来源核验摘要](docs/phase3a/evidence/)

运行入口包括 `tests/phase3a_a0.py`、`scripts/prepare_phase3a_data.py`、`scripts/run_phase3a_queue.py`、`scripts/analyze_phase3a.py`。原实验的输入、缓存与逐样本记录见本地证据包。公开配置中的数据、A0 门禁和校准路径对应原工作目录。按公开源码复验时，应在自己的运行目录生成并验证这些前置材料，再登记新运行的哈希和封存记录。精确复核原运行使用原始证据。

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

## 公开版本与复现记录

公开版本包含实验代码、测试、配置、来源和分组结果。两份汇总表分别覆盖 [原生基线](results/public/native_summary.csv) 和 [独立记忆召回](results/public/review/recall_summary.csv)。逐样本结果、原始日志、权重、下载缓存和研究草案保存在项目的本地审核材料中。使用上面的下载与评估命令可以在自己的环境中生成新的输入和结果。

公开 Git 历史经过文件范围筛选。原始运行记录中的提交哈希按采集值保存，可用 [提交映射](SOURCE_COMMITS.tsv) 找到对应的公开源码版本。映射保留受核验的执行源码和配置字节。发布版调整过部分说明文字。公开摘要和 seal 描述的是原实验，完整 seal 复核需要具备对应的原始文件。

最终验收与正式结果采用 `chunk_size=256`、`TRITON_F32_DEFAULT=ieee`、`STATE_DEBT_SCAN_PRECISION=fp64_cumsum`。这是项目进程内的原生Triton数值补丁，非完全未修改的官方kernel；官方单Token CUDA更新未改。chunk16仅是保留的失败诊断，不能作为充分修复。正式阈值保持原逐元素allclose、相对L2和补充max归一化上限，未放宽通过。详见BASELINES与docs/scan_precision.patch。

`configs/benchmark.json`控制模型、CUDA设备、数据/manifest、dtype、任务、预算、种子和统计窗口；`--smoke`/`--resume`选择能力或续跑模式。`configs/matmamba.json`提供相同的官方checkpoint固定tier配置入口（`--config`）；CUDA组件回归测试使用固定fixture和CLI参数，不支持CPU替代。更改数据或precision必须重新门禁并冻结manifest，不能复用既有结果标签。

来源记录限制：既有运行原始Git commit为空、dirty=False因Git所有权错误无效。原文件保留；`results/public/provenance_addendum.json`逐源码SHA256与历史commit核对，给出可复现的canonical commit，不能证明原运行HEAD/dirty状态。后续入口在Git查询失败时立即报错。该问题计入初次交付的 PARTIAL 判定。

## 第二阶段严格复核与独立召回（2026-12-03）

初次交付的 PARTIAL 记录保留作为历史结论。准入规则见 `docs/PHASE3_ENTRY_CRITERIA.md`，补丁、来源和任务细节分别见 `docs/NUMERICS_REVIEW.md`、`docs/PROVENANCE_REVIEW.md`、`docs/RECALL_REVIEW_PROTOCOL.md`。

本轮使用 `review_provenance.capture` schema2；旧 `runtime.provenance` 只保留作历史兼容，不能将旧记录器的字段缺陷追溯修复。新实验应先提交干净关键源码，显式绑定消费数据、模型与tokenizer文件，完成后seal；源代码AST审计以 `docs/precision_source_manifest.json` 锁定的官方两文件为输入。

复核入口为 `tests/precision_review.py`（forward/gradient）、`tests/model_precision_review.py`（真实模型长cache/成本）、`tests/calibration_precision_review.py`（真实完整mixer FP64 VJP/新校准）。生成及数据审计依次使用 `scripts/prepare_recall_review.py`、`tests/recall_data_review.py`；只在Validation Full能力筛选后运行 `scripts/select_recall_review.py`，冻结selection再生成Test。已有数据/结果目录禁止覆盖，正式复验应采用独立版本目录；不要为重现报告重新选择Test难度。

`src/recall_review.py` 支持 `--config`、`--mode validation/test`、`--model`、`--selection`、`--calibration-file`、`--gradient-gate`、`--output` 和 `--resume`。原子journal逐行续跑要求相同实际Git、关键源码、协议和输入；resume命令选项如实保存，协议hash另排除调度标志。资源等待控制器 `scripts/run_review_queue.py` 要求GPU持续空闲30秒，其他任务出现时自己的子进程退出并保留已完成样例。不得同时启动两个相同输出目录的writer。

在持有原始审核材料和原始实验 Git 历史的工作副本中，可执行以下独立 CPU 审计：

```bash
.venv/bin/python scripts/audit_recall_results.py --runs results/private/recall-test-130-v1 results/private/recall-test-370-v1 --output results/private/recall-final-audit.json
.venv/bin/python scripts/verify_review_run.py results/private/recall-test-130-v1 results/private/recall-test-370-v1 --output results/private/recall-test-provenance-verification.json
```

全部完整前置run也必须通过verifier。公开导出使用 `scripts/export_review_evidence.py`，保留原JSON与seal，raw仅gzip并记录未压缩SHA；未完成run明确不算PASS。原始journal、stderr和失败日志留在private审查包，权重与大型原始数据不进入公开Git。最终公开安全检查使用 `scripts/audit_public.py`；这不执行push。

## Phase 3B-0

本次公开版本提供阶段代码、冻结配置、汇总统计、图表和来源核验摘要。逐样本输入、原始运行记录、完整封存清单和审查归档保存在实验工作副本。

[来源核验摘要](docs/phase3b0/provenance-summary.json)保留实际运行时记录的提交号。公开源码对应关系见 [SOURCE_COMMITS.tsv](SOURCE_COMMITS.tsv)。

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

## Phase 3B-0R

[阶段报告](PHASE3B0R_RESULTS.md)、[冻结协议](PHASE3B0R_PROTOCOL.md)、[原生 CUDA 验收](PHYSICAL_NARROW_VALIDATION.md)和[性能剖析](PROFILE_ANALYSIS.md)记录真实物理缩宽复核。系统优化路线为 CONDITIONAL GO，新恢复算法为 NO-GO。

预打包和紧凑缓存使两模型的完整 gap 恢复请求相对 Native Full 改善约 6.75% / 6.88%。同样预打包的 Full 仍更快，简单完整重算仅占请求约 1.8%。质量、显存、实际计时和范围详见报告。Nsight 硬件流量采样超时，原失败记录已保存。

[来源核验摘要](docs/phase3b0r/provenance-summary.json)列出八组成功实验和一组采样超时记录。实际运行提交与公开源码提交的对应关系见 [SOURCE_COMMITS.tsv](SOURCE_COMMITS.tsv)。公开代码、配置、汇总表和图表与本地实验记录对应，完整私有输入与日志保存在实验工作副本。
