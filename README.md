# Mamba-State-Debt — Phase 2

本阶段只建立基线和 benchmark，不实现 IDEAS.md 新方法，不执行 State Debt 核心假设实验。当前状态 **PARTIAL**：4,070条正式质量记录完成，原生门禁通过但使用已标注数值补丁，原始Git字段缺陷保留。完整基线、比较限制、失败与阶段状态见 BASELINES.md 和 `results/public/STAGE2_REPORT.md`；代码来源与修复见 docs/CODE_AUDIT.md。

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
