# Phase 3A 实验协议

2026-12-03。参考提交 5dc5691。范围为 A100、Mamba2-130M/370M、FP32、batch 1、IEEE Triton 和已验收 fp64_cumsum 补丁。顺序为 A0 → H1 pilot → H2 pilot → 冻结确认矩阵 → 独立确认。记录所有失败与阶段性调整及其发生时间。

## A0 验收

冻结的输入、硬件路径与原 Phase 2 阈值见 configs/phase3a-a0.json。必须通过 100% 宽度、零长度区间、固定窄宽、逐层同输入 replay 与 shadow、首个恢复 token 前清零、分支/重置、错误状态/索引/卷积历史负例。两个真实权重模型均运行，另用 4 个原始 B/C 组及两种 RMSNorm 门控顺序与独立显式 PyTorch 方程对照。Full 与固定窄路径使用同 token 序列、同 prefill 切分和原始 native step。原阈值 atol=.002、rtol=.0002、relative L2≤.00002。任何失败先保留并定位，不开展 H1/H2。

## 定义和初始科学计划

F 是相同 token 的始终 Full 轨迹。A 是先完整 prefill、按固定宽度处理 gap、再恢复所有 heads 的真实轨迹。L 从 A 的缩宽前 checkpoint 出发，对已冻结的逐层 mixer 输入运行完整局部更新。L 的读出不参与其他层生成，Oracle 输入采集、额外计算和缓冲均计量。各策略保持完整 Conv 历史，从而隔离 SSM 停更语义。Zero 只在恢复瞬间清零原 inactive head。Shadow 在 gap 内始终更新所有状态，仍使用窄读出。

H1 的对照为恢复后 Freeze 对 Full。Static Narrow 是幅度对照。Zero、Decay-only、Shadow、完整历史重算是机制对照。首个恢复 token 进入完整模型后才开始取 logit，目标为下一个固定 token。预定窗口 1、8、32、128；每个序列先算窗口内平均，再按文档配对。报告 NLL/PPL、KL、state 和召回答案准确率及概率。宽度约 67/83/92/100%，gap 32/128/512 是候选，先以小 pilot 测量计算和数值条件，避免笛卡尔积。

H2 用同一边界的逐层 A、L、F 查分解残差、归一化范数及夹角。主质量对照为局部所有状态恢复后与 Full 的 nats/token。成对诊断包括首/中/尾/Anchor 单层或全层、缺失/所有 head、Conv/SSM/联合恢复，以及完整状态替换和历史重算。前者是机制诊断 Oracle。若 L 质量与 Full 的差值界限低于最小效应，只支持在测得条件下影响较小。

Discovery 包括已使用的 Phase 2 冻结样本。Confirmation 必须先锁定新的自然文档和关联召回样本族、生成配置及哈希，先验证同轨迹 replay 噪声和 Full 能力。主要自然语料效应阈值为 0.02 nats/token，召回准确率阈值为 5 个百分点。独立统计单位为文档或样本族。同族变体和策略共享配对索引。两模型×两假设四个主检验使用 Bonferroni 家族控制，报告 95% 和校正后的 98.75% 配对 bootstrap 区间；预定确认对照和样本数在 pilot 后另行锁定。次要诊断不用于替代失败的主检验。

## 相关工作和归因

- Mamba2 的 SSD 数学和官方 CUDA/Triton 路径是状态方程与 Full 对照基础。实验使用已归档的运行版本和原补丁，实测来源按 schema2 保存。[SSD 论文](https://arxiv.org/abs/2405.21060) · [Mamba 官方代码](https://github.com/state-spaces/mamba)
- ReplaySSM 将同一输入轨迹的状态分为 checkpoint 与近期 input buffer，目标包括减少状态写入、支持投机回滚及提高量化稳定性。作者提供了独立代码及服务集成。本实验的局部 replay 是机制 Oracle，研究其与始终 Full 的跨层轨迹差异。[ReplaySSM 论文](https://arxiv.org/abs/2610.13778) · [作者代码](https://github.com/Johnny-Liou/ReplaySSM)
- CHASE v2 已研究循环 SSM 早退导致较深循环缺更新，并以适配训练缓解。这里固定预训练 Mamba2 权重，操纵 head width 和恢复边界；没有核实可直接复现的 CHASE 作者训练实现。[CHASE v2](https://arxiv.org/abs/2607.10110v2)
- MatMamba 提供嵌套宽度与官方权重，沿用第二阶段可比边界。Zoology 提供关联召回任务代码，本项目测量零样本自然语言关联召回。[MatMamba](https://arxiv.org/abs/2410.06718) · [作者代码](https://github.com/GenRobo/MatMamba) · [Zoology](https://github.com/HazyResearch/zoology)
