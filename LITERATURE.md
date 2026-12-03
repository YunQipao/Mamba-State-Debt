# State-Debt 独立文献调研（2026-11-30）

共 24 篇（不含工程资料）。状态：本轮实际检索 + 上一阶段文献索引继承。原文、作者结果、本文推论分开；不构成已复现或绝对无撞车证明。正文核验指指定章节/表，不等于全文逐字或代码执行；摘要核验与历史继承分别标记。未确认 venue/仓库/数字保留待核，不作推断。各 paper 链接可访问时自行获取版本化 PDF；本地 DNS 无法下载，papers/ 提供来源索引与阅读任务而非伪造 PDF。

## 1. 分类文献清单

|ID / 原文|年份及发表状态|方法、模型/任务、作者结果|官方代码/关系|核验级别|
|---|---|---|---|---|
|L01 [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)|2023预印本；COLM 2024（正式 venue 建议再查会议页）|输入依赖选择性 SSM、hardware-aware scan；语言建模及长序列实验；具体速度口径未摘录|[Mamba](https://github.com/state-spaces/mamba)；expanded-path 基础|历史索引继承；本轮未逐项重开原文，正式实验前确认具体表及代码。|
|L02 [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://proceedings.mlr.press/v235/dao24a.html)|ICML 2024|SSD；核心层相对优化 selective scan 2–8×；LM/MQAR|[Mamba](https://github.com/state-spaces/mamba)；head/P/N/group 结构、闭式 recurrence|本轮官方 PMLR 摘要确认；SSD 的 2–8× 是核心层而非端到端。|
|L03 [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569)|[ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html)|改进离散化、复数状态、MIMO；1.5B平均下游准确率较 GDN 高0.6pp，MIMO再+1.2pp|[Mamba repo](https://github.com/state-spaces/mamba)；验证 generalized transition，不能套用 scalar decay|历史索引继承；本轮未逐项重开原文，正式实验前确认具体表及代码。|
|L04 [An Empirical Study of Mamba-based Language Models](https://arxiv.org/abs/2406.07887)|2024；venue未核|同数据比较8B Mamba/Mamba2/Transformer，最多3.5T token；混合架构优势与检索弱点|代码未核；扩大模型和任务理由|历史索引继承；本轮未逐项重开原文，正式实验前确认具体表及代码。|
|L05 [Elastic On-Device LLM Service](https://xumengwei.github.io/files/MobiCom25-ElastiLM.pdf)|MobiCom 2025（作者 repo）|离线重排一致单元、LoRA恢复、请求间切换与内存指针、prompt orchestration；性能数字本次未逐表核|[ElastiLM](https://github.com/yinwangsong/ElastiLM)；当前静态方案最直接冲突|本轮 MobiCom accepted list 与作者 repo 确认；手机 NLP/agent 与合成 trace，正文速度未复核。|
|L06 [MatMamba: A Matryoshka State Space Model](https://arxiv.org/abs/2410.06718)|2024预印本；正式 venue 本次未由会议页确认|Mamba2嵌套维度联合训练；35M–1.4B，FineWeb/ImageNet，抽取子模型质量可匹配/优于独立训练|[作者链接](https://github.com/ScaledFoundations/MatMamba)；同样是 elastic Mamba，不能仅用免训练区分|本轮 HTML §3.2–3.5、§4；作者声称按需选 slice，未在所核段落见序列中途历史恢复协议。|
|L09 [Mamba-Shedder: Post-Transformer Compression for Efficient Selective Structured State Space Models](https://aclanthology.org/2025.naacl-long.195/)|NAACL 2025|不同粒度移除模块、分析敏感性；最高1.4× inference speedup，不能与当前 slow wrapper 相比|[作者代码](https://github.com/IntelLabs/Hardware-Aware-Automated-Machine-Learning)；结构/层敏感性强对照|本轮 ACL Anthology 摘要确认；最高 1.4× 是作者特定设置。|
|L10 [SparseSSM: Efficient Selective Structured State Space Models Can Be Pruned in One-Shot](https://proceedings.mlr.press/v306/tuo26a.html)|ICML 2026|SSM适配 OBS one-shot pruning；50% SSM weights 剪除、无需微调且有限性能损失；zero-shot|[SparseSSM](https://github.com/CFinTech/SparseSSM)；权重稀疏≠state width或实际延迟|本轮 PMLR 摘要确认，权重稀疏不是 state 宽度；repo 链接继承、未运行。|
|L11 [Skip RNN: Learning to Skip State Updates in Recurrent Neural Networks](https://arxiv.org/abs/1708.06834)|ICLR 2018|学习跳过更新、复制旧状态，缩短计算图；序列任务，数值未核|[作者页](https://imatge-upc.github.io/skiprnn-2017-telecombcn/)；freeze是必要对照，不能把 skip 当新思想|本轮 arXiv 摘要确认；预算约束跳更新；作者代码入口 https://imatge-upc.github.io/skiprnn-2017-telecombcn/ 。|
|L12 [Variable Computation in Recurrent Neural Networks](https://arxiv.org/abs/1611.06188)|ICLR 2017（本轮核验）|学习逐时间步可变运算量；[作者页](https://ai.meta.com/research/publications/variable-computation-in-recurrent-neural-networks/)；具体指标未核|代码未核；部分更新及宽度切换等价机制的先例|本轮 OpenReview ICLR 2017 正式版 https://openreview.net/pdf?id=S1LVSrcge 检索摘要确认；音乐、bit/character LM；尚未逐表阅读。|
|L13 [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983)|2016预印本|学习每个输入输出之间计算步数，parity、addition、sorting、字符LM|代码未核；动态预算一般思想，不涉及 Mamba state mapping|历史索引继承；本轮未逐项重开原文，正式实验前确认具体表及代码。|
|L14 [GHOST: Unmasking Phantom States in Mamba2 via Grouped Hidden-state Output-aware Selection & Truncation](https://proceedings.mlr.press/v306/menezes26a.html)|ICML 2026|forward-only近似 balanced truncation，联合可控性可观测性；130M–2.7B，N轴状态维度减50%，WikiText2 PPL约+1|[GHOST](https://github.com/Menezmic21/mamba2_ghost)；输出感知重要性高冲突；与 P 轴区分|本轮 PMLR 摘要确认；50% N 轴、约 +1 PPL（原作者协议）。|
|L16 [Balanced State Subspaces with Spectral Rank Allocation for Mamba-2 State Compression](https://arxiv.org/html/2610.36617)|2026 预印本（本轮正文）|BASS 联合 Gramian + N 轴基变换、SPAR / SPAR-R 层间秩与 retrieval floor；130M–2.7B，WikiText2、LAMBADA、passkey；Table2 50%保留平均 +0.3 PPL vs GHOST +1.6；§6.5 passkey 和 LAMBADA 分配偏好不一致；附录 Table23 温和位预算量化强。|代码未确认；上一阶段 HARP 名称改为本轮正文 SPAR，不能重复 norm 与 output value 不同。|本轮正文 §4–6、Table2/3/23；代码状态待核。|
|L19 [Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models](https://proceedings.mlr.press/v267/chiang25a.html)|ICML 2025|Mamba1/2 W8A8/W4A8/W4A16、状态量化；8B prefill1.3×、generation3×，4× memory、平均准确率−1.6%（整体量化口径）|[项目](https://hychiang.info/projects/quamba2/)；8bit强基线|历史索引继承；本轮未逐项重开原文，正式实验前确认具体表及代码。|
|L30 [Marconi: Prefix Caching for the Era of Hybrid LLMs](https://arxiv.org/abs/2411.19379)|[MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/7c180af017258d239bac6248d1eb26ac-Abstract-Conference.html)|SSM+KV整体 prefix admission/eviction，reuse预测与FLOP效率；最多34.4×token hit，TTFT −71.1%或617ms|代码未核；缓存调度已有成熟先例|历史索引继承；本轮未逐项重开原文，正式实验前确认具体表及代码。|
|L31 [ReplaySSM: Cache SSM Inputs, Not State](https://arxiv.org/abs/2610.13778)|2026-10-09预印本|checkpoint+近期输入，周期flush、指针rollback、双精度checkpoint；vLLM Mamba2/GDN，batch256四混合模型1.20–1.47×，两120B级投机解码约1.8×|[ReplaySSM](https://github.com/Johnny-Liou/ReplaySSM)；闭式 replay 本身非独创，P1必须明确轨迹差异与不完全信息|本轮 HTML §3–7、附录 F/G、代码链接；其输入完整记录，输出与 checkpoint 写入分离；不主张未计算输入可免费重放。|
|CHASE [CHASE: Cache-Hole-Adapted Skip Exit for Looped State-Space Language Models](https://arxiv.org/html/2607.10110v2)|2026-09-02 v2；预印本|§3.2/§5.3–5.4：训练时 pack 活跃 token 并让模型适应 cache hole，140M/370M looped Mamba，Mano、p-hop、LM、下游；370M 未适配 skip 最差 PPL +4788%，适配约 +3–4%（Fig2）。|作者代码未核实；[项目页](https://interactive-active-ai.github.io/Aha-Looped-Transformer/papers/chase/)；主要威胁 P1，depth 跳步和 head 宽度不同但缺失递归历史相同。|本轮正文|
|ESSH [Elastic Selective Spectral Hybrids for Train-Once, Export-Many Budgeted Inference](https://arxiv.org/html/2609.32486v2)|2026-11-18 v2；预印本|选择性谱通道、两速率弹性训练、独立导出；370M/1.53B、LM、MQAR、needle、跨域；作者报告 1.53B B300 batch1 1.37ms/token；比较 Mamba2/3。|arXiv 附件 supplementary_code.zip，仓库未确认；P1 静态 tier 竞争；不能直接把导出视作中途状态恢复。|本轮正文目录及摘要/检索|
|ESSSM [Elastic Spectral State Space Models for Train-Once Budgeted Inference](https://arxiv.org/abs/2601.22488)|2026-10-31 v4；预印本|Hankel 谱通道前缀、budget dropout、门控；训练一次导出多预算，具体 benchmark 数值未复核。|仓库未确认；与 ESSH 同一谱弹性路线，不算两套独立强基线。|本轮摘要|
|CLOCK [A Clockwork RNN](https://proceedings.mlr.press/v32/koutnik14)|ICML 2014|固定多时钟的 hidden modules；音频生成、TIMIT、在线手写识别，作者报告减少参数并提升速度/性能；未摘录数值。|代码未核；固定更新周期与 shadow/freeze 必须比较。|本轮正式摘要|
|SNAKES [Snakes and Ladders: Accelerating SSM Inference with Speculative Decoding](https://proceedings.mlr.press/v262/wu24a.html)|NeurIPS ENLSP workshop 2024|SSM Markov state 回滚与投机解码；吞吐、batch 资源利用，数值未复核。|ReplaySSM Appendix A 指向 STree 中的两种实现；独立仓库未确认。P1 回滚并非新颖。|本轮正式摘要及 ReplaySSM App A|
|STREE [STree: Speculative Tree Decoding for Hybrid State-Space Models](https://arxiv.org/abs/2505.14969)|2025 预印本；正式 venue 待核|混合 SSM 的树式验证、分支状态恢复；具体模型与吞吐数字未复核。|[STree](https://github.com/wyc1997/stree)（ReplaySSM附录）；固定输入轨迹回滚对照。|本轮摘要/ReplaySSM引用|
|UNIQL [UniQL: Unified Quantization and Low-rank Compression for Adaptive Edge LLMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/370fa2e691f57eb319bc263a07dad4a5-Abstract-Conference.html)|ICLR 2026|可配置压缩、SSM-aware weight sorting、quantization-aware SVD；作者摘要报告排序步骤加速20×，不是模型整体加速；模型表未复核。|代码待核；P1 不能把 state-aware 静态重排当贡献。|本轮会议摘要|
|MIGRATION [An Exact Instrument for State Usage in Selective State-Space Models, and the Input-Driven Migration It Reveals](https://arxiv.org/html/2607.11796v2)|2026-08-11 v2；预印本|§3–5：per-mode Gram 分解、冻结 B/C/dt、两遍 oracle；Mamba1 130M–2.8B/Falcon7B/Mamba2；半预算 Table3 130M static12.19、past11.69、oracle10.14、full10.37；Mamba2 仅 pre-norm 分解精确。|[selective-layer-audit](https://github.com/isrlab/selective-layer-audit)（正文）；P2 核心，必须复现 past-only vs oracle。|本轮正文 §3–5/Table3–4|

## 2. 领域图谱与关键基线
- L01–04：选择性 SSM、SSD、Mamba3、规模及召回边界；P1 初期限定 Mamba2 实数标量 head 转移，Mamba1 后续外推，Mamba3 不套公式。
- L05–10、UNIQL、ESSH、ESSSM：重排、弹性训练和静态结构压缩；作为固定 active-set 质量/预算参照，不能当成无状态路径的动态切换解法。
- L11–13、CLOCK、CHASE：跨时间自适应及跳步；CHASE 已经直接揭示状态缺失，并通过训练适配，必须正面讨论。
- L31、SNAKES、STREE、L30：缓存、局部重放与投机回滚；恢复同一轨迹不等于恢复从未计算的轨迹。
- L14/L16/L19/MIGRATION：状态重要性、压缩和输入迁移，提供状态保留优先级参考，但必须区分 N/P/head 轴。

|优先基线|竞争力/作者证据|后续复现协议|难度和边界|
|---|---|---|---|
|MatMamba (L06)|直接的嵌套 SSM；作者 §3.5 明确按预算选择模型切片|查 checkpoint、state layout、step API；先同宽度固定推理，若有中途模式直接测，否则以明确标记的适配测试，不冒充官方|中；联合训练的模型与 frozen Mamba2 不同，分轨报告|
|CHASE|直接 state hole，370M 修订版 Figure 2 显示继续训练缓解退化|先复现 cache-hole 语义与冻结/适配差异；若作者权重/代码不可用，只对比可独立定义的 skip 策略并保留 paper result，不声称完整复现|高；loop-depth、训练适配与 P1 head-width 冻结模型不同，原文训练成本超出试点|
|ReplaySSM (L31)|高性能精确局部重放、output-only 与 checkpoint 分离|用作者算法/代码测相同 shape、dtype、窗口和完整输入；另外使用 narrow-trajectory replay；真实 CUDA kernel 支持待验|高；大 hybrid/高 batch 数字不可迁移到 4090 小模型|
|VCRNN / Skip RNN (L11/12)|动态部分计算及冻结/复制旧 state 的先例|冻结/只衰减/按固定时钟补更新；固定 pretrained Mamba2，标明机制基线非原始网络复现|低；机制而非 LM 原论文成绩|
|ESSH (2026 v2)|最新 train-once/export-many 架构，有作者 batch1 延迟结果|可获得权重再用其固定 tier，测相同 NLL 相对 full baseline；不训练 1.53B 全模型|中高；架构、训练预算、硬件不可直接匹配|

附加必要上界：always-full、full checkpoint 后同 tokens 精确全模型 replay；always-narrow、zero/freeze/decay、always shadow、fixed interval replay、static random/grad/anchor 都在同一 Mamba2 权重比较。L09/L10 权重裁剪与 P1 的动态 head budget 不同，作为背景或固定宽度替代方案；不强制以异架构数字作主表。

## 3. 最近工作逐项创新性核查
|工作 / 证据|问题与假设|机制及场景|实验与贡献|P1 真正待证新增 / 风险|
|---|---|---|---|---|
|CHASE v2 §3.2, Fig2, §5.4|真实 early exit 让后续 token 看到不完整状态；训练与执行分布错配|looped depth；退出 token 从深层 conv/scan 中移除，继续训练混合 dense/holed forward|140M/370M，控制 iso-param/iso-FLOPs，skip 退化与适配、prefill cost|直接覆盖“跳过更新导致错误”这一发现。P1 必须在相同冻结权重、恢复完整 head、原 token 时间轴、显式反事实 oracle 下研究误差分解与恢复开销；不能仅换 width 或新名称。风险很高。|
|ReplaySSM v1 §4/5/6, Appendix F|state I/O、投机 rollback、量化误差|保存 post-conv inputs + dt，checkpoint 周期刷新，输出重算，保留同一轨迹的数学信息|vLLM Mamba2/GDN，作者报告 batch256 1.20–1.47×；附录分析 decay 忽略 checkpoint|局部输入完整时精确 replay、延迟物化、衰减技巧均不新。P1 要测未计算输入/被缩窄上游改变的输入造成不可恢复分量，和保留日志成本；风险高。|
|MatMamba §3.2–3.5|一个模型包含不同计算量子网络|联合训练 nested width、Mix'n'Match、按请求/输入需求选择 slice|35M–1.4B；FineWeb/ImageNet，比较独立训练模型|宽度嵌套与动态需求已解决；所核段落未说明恢复被停更历史及 full-width oracle。实际 step 语义须验证；风险高。|
|VCRNN / Skip RNN|每时间步部分计算或跳状态更新|学习 mask 或复制旧状态，预算训练|字符/bit LM、音乐或序列任务|freeze 和可变宽度计算已有先例，P1 需要理论误差/信息界与恢复策略，不主张首次变宽。风险中高。|
|ESSH v2 §4–5, App D|部署多容量与可选择性记忆|谱通道、选择性 decay/write/read，训练与独立导出|作者 1.53B B300 延迟与多预算质量|谱有序性和独立导出非贡献；所见正文目录未显示同序列双向 head 恢复。风险中高。|

## 4. 已解决、部分覆盖、待检验
已解决：nested width、静态重要性排序、缺失 state 导致后续质量退化（CHASE）、同轨迹 checkpoint/replay（ReplaySSM）、多时钟更新。原 Phase18 数值失败不能据此证明结构不等价；P1 不将路径置换当贡献。

待检验：给定同一个冻结模型、同一 token 历史、相同预算调度，能否分解恢复误差并用可获得信息改善质量/成本；对照窄模型的真实局部输入和全模型反事实输入，是否有可测的恢复差距；有无小成本的风险上界或调度规则避免劣化。不能凭标题/无关键词断言论文未做。尤其 CHASE 的 hole 本质相同，如果 P1 最终仅仅改用 head 或训练 adaptation，创新不足。此时保留课题为可恢复性边界研究，向用户提交是否继续的决定，不自动删除。

审稿质疑与应对：①“只是 replay”→报告两条轨迹与 input-availability ledger，并用 exact replay oracle 验证；②“只是 CHASE 变宽版”→在冻结常规 Mamba2 上证明 adaptation 与恢复是不同问题，并与同等质量/训练成本对照；③“没有速度”→机制文章至少给可度量质量/计算成本，系统主张需要真实 kernel；④“只在小模型”→至少另一尺度及 Mamba1；⑤“随机调度不真实”→固定 schedule 是因果控制，另以外部 budget trace 评估但不捏造生产 trace。

## 5. 检索记录与下一阶段文献门槛
实际检索词组：dynamic width / recurrent state recovery / elastic inference / state skipping / lazy updates；MatMamba elastic inference / ReplaySSM replay window / cache-hole adaptive exit；elastic spectral hybrids / skip RNN / clockwork / variable computation；STree rollback / state checkpoint / adaptive edge SSM。检查 arXiv 版本而非旧标题：2607.10110 v1 的 Looped State-Space 标题已经被 v2 CHASE 替换；2610.36617 正文术语 SPAR/SPAR-R 替换上一阶段 HARP 记录。尚未逐仓库 checkout、运行或完整 review 所有附录。下一阶段 G0 固定各版本、license、model sha、记录实测能力；若发现完整重复，提交风险报告，不能自动改题。无最新工作“绝对不存在”声明。
