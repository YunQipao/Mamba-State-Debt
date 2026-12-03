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

## 确认协议冻结

A0 20/20，通过两规模原生路径。130M H1 和 H2 pilot 分别为 25 和 22 条记录，仅用探索划分。100% 宽度误差为零，完整重算和 Full 的质量噪声约为 1e-6 nats/token。H2 pilot 的固定局部 replay 与 Shadow 在既定阈值内一致。全层缩宽的探索质量差值方向随文档变化，因此按初始计划的中间宽度、最短候选 gap 和双侧估计确认持续影响，没有采用最极端的探索配置。

- 主条件是两模型、512-token prefill、32-token gap、所有层约 83% 宽度、Gradient 固定排序。按 head 整数实施，130M 每层 20/24、370M 每层 27/32。自然语料 40 篇每个模型均执行 Full、Freeze、局部所有状态恢复，并逐例核对 Shadow 与 replay 的边界状态。观测位置 1、8、32、128 的累计窗口，同时单列位置 2–8。
- 在两个模型中分别检验 H1 的 Freeze−L 和 H2 的 L−F。主指标为恢复位置 1–8 的文档平均 ΔNLL，H1 的 Freeze−F 为总影响对照。H1 的持续性另要求在位置 2–8 方向相同且 95% 配对区间排除零。H2 的几何条件要求主条件下游层的中位跨层 SSM 相对 L2 高于 A0 容差的 100 倍，且同输入 Shadow/replay 逐例通过。将效果方向及其改善或损害分别报告。
- 四个主效应用 20,000 次文档配对 bootstrap，种子 832028。报告 95% CI 和家族校正的 98.75% CI。两模型的校正区间均在 ±0.02 nats/token 的同一侧之外并满足各自机制条件时判 SUPPORTED。两模型校正区间均被 ±0.02 包含时，判当前质量命题 UNSUPPORTED，同时报告可能存在的几何差异。其余证据不充分或跨条件不一致判 PARTIAL。缺少可靠完成样本或无法通过对应门禁判 BLOCKED。
- 另有同预算 Random seed 0 与 Anchor 两种预定敏感性测试，使用固定顺序的前 8 篇确认文档。仅比较相同模型和配置内的配对状态，结果为次要证据。
- 独立召回 48 族、每族两个颜色交换变体。事实位于查询前最后 128 个 context tokens 中，查询位于恢复区间，Full、Freeze、L 使用同一个已冻结的样本。按族 bootstrap，完整词表目标概率与四标签准确率分别报告。能力门槛为 Full 的 95% 下界超过 30% 且 Full−Null 配对下界高于 5 个百分点。召回 Δ准确率 5 个百分点为次要最小效应，不以召回替代自然语料主检验。
- 数据由固定 WikiText train Arrow 中未参加第二阶段的文章和新合成实体组成。旧实验用过的规范化文章、257-token 前缀和完整实体键均排除，探索/确认中每篇文章和每个实体只进入一组。精确排除不验证近重复或预训练污染。确认数据冻结后只检查了输入长度与哈希，修正了 10 条更长空查询所需的 cache capacity。
- 完整配置和数据及 pilot seals 在 configs/phase3a-confirmation-lock.json。保持两模型、全部已选样本及失败记录。只有技术失败可在同一 commit 和数据下续跑。若数值或能力门槛失败，如实记录并按预定规则判断，不删样本、改难度或重新挑选主方向。
