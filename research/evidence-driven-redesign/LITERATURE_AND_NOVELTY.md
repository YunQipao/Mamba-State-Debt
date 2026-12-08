# 原文核查与竞争边界（2026-12-08）

近三年为主，HALP为经典先例。下载原文快照、URL、SHA/失败在私有assets/evidence-driven-redesign/sources/manifest.json。网页检索发现不等于完整复现；本轮不宣称运行下列作者系统。GHOST/Replay代码锁和精读文件复用I私有来源；新vLLM API请求失败保留，未把未读取的HEAD当锁定代码。

|工作/官方原文|已验证机制/与本轮关系|不能据此自动认领的创新|
|---|---|---|
|[GHOST](https://proceedings.mlr.press/v306/menezes26a.html)|已有输出感知状态坐标选择与物理截断，代码Menezmic21/mamba2_ghost|状态重要性与直接截断|
|[BASS/SPAR-R v2](https://arxiv.org/html/2610.36617v2)|固定子空间、非均匀谱秩与检索保护层|普通功能保护、层级秩分配|
|[SPARE论文](https://arxiv.org/html/2611.07552v1)、[vLLM RFC69854](https://github.com/vllm-project/vllm/issues/69854)|论文已含异构秩、写入补偿、packed布局、Graph和prefill；RFC描述原Conv后投影、紧凑FP32状态、复用现有算子|A仅做直接低维、对齐或异构秩不足够。RFC原型报告与论文数字不同，不能当本项目复现实测|
|[SinkState](https://arxiv.org/html/2611.14246v1)|在线低秩、缓冲写入、CPU合并，较大混合模型服务|动态低秩+offload组合；不能只改为Agent名字|
|[ReplaySSM](https://arxiv.org/html/2610.13778v1)|checkpoint+局部输入buffer、周期物化与输出分离；小batch不是主要优势点|普通递推因子、重放、指针rollback、减少状态写回|
|[SketchSSM v2](https://arxiv.org/html/2609.33051v2)、[代码](https://github.com/SNU-ARC/SketchSSM)|保留完整写入，用紧凑sketch降低逐步读；状态容量与访问流量目标不同|“读写解耦”或简单state sketch|
|[SpecLA](https://arxiv.org/html/2607.16673v1)|树/链依赖验证、compact factors恢复接受状态、延迟状态写入|B精确分支因子本身；需长生命周期暂停/多次恢复与真实容量SLO缺口|
|[Marconi](https://arxiv.org/html/2411.19379v1)|混合模型prefix准入/淘汰，复用概率与节省计算/占用比|按复用率选checkpoint不是新调度|
|[HALP](https://arxiv.org/abs/2110.10811)|实测延迟表与资源分配，非SSM经典强方法|离散秩+knapsack或普通硬件搜索|
|[MatMamba](https://arxiv.org/abs/2410.06718)|嵌套维度与联合训练|多宽训练、LoRA和任务混合不是新贡献|
|[Quamba2](https://proceedings.mlr.press/v267/chiang25a.html)|Mamba1/2多种权重/激活量化，递归输入重排与分组量化|INT8/INT4对照不能省略；本轮状态量化代理不称Quamba2完整复现|
|[vLLM当前prefix文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)|已有Mamba共享prefix junction、fork保护与Replay兼容|普通prefix共享/延迟物化已有，不因换Agent工作负载自动新颖|
|[Native Dual Pools](https://arxiv.org/html/2610.15755v2)|已比较物理paging、Conv packing、checkpoint lifetime与admission；部分continuation正确性仍未决|B必须核对完整分支恢复正确性和真实SLO，而非仅物理页面|
|[When Which What to Fork](https://arxiv.org/html/2611.35172v1)|Agent客户端leader–follower、准入与checkpoint选择，收益不能拆成每模块|B不能认领Agent fork策略首创；潜在区别在引擎内部递归表示与长期恢复成本|

## 候选贡献的窄范围

A潜在增量只可能是受独立功能约束的执行/持久表示联合设计并超过SPARE/GHOST/BASS；本轮bucket不是它。B潜在增量是跨分支生命周期、祖先保留成本、尾延迟约束下的表示切换，须与框架共享checkpoint、SpecLA/Replay和Marconi对照，不能只声称新因子恒等式。C需要证明功能恢复**成本曲线**和跨任务不可替代性，普通单预算分数没有贡献充分性。D须先排除追加权威纠错、结构账本/RAG、编辑后重算已全部解决。

工程重叠不等于问题解决：例如SPARE有相关机制但不自动满足本项目的保护层/三类记忆/长暂停分支约束。反过来，没有已运行竞争系统时，也不能声称这些约束是对方未覆盖的实测缺口。当前新颖性均为条件判断。

## 补充针对C/D的近邻核查

[Pruning Laws v2](https://arxiv.org/html/2504.04342)已含任务/方法特定退化与恢复分析；[Cost-Normalized Post-Compression Adjustment v2](https://arxiv.org/html/2609.06076)已比较MoE剪枝后LM/KD、参数范围和GPU成本。因此C不能把“剪枝后要恢复”“画预算曲线”或换成SSM本身当贡献。候选增量须涉及即时计算结构与递归子空间在功能保留/重新学习中的不同限制，并且不被初始质量或普通任务配比解释。

D已有[ChronoMem v2](https://arxiv.org/abs/2607.27773)、[Dependency-Guided Rollback Repair v2](https://arxiv.org/abs/2608.10502)、[Execution-State Unlearning](https://arxiv.org/abs/2609.04875)，分别覆盖版本回滚、依赖追踪选择重放及跨提示/记忆/cache状态清理。故普通权威纠错+回滚/重放不够新；只有纯SSM不可裁切状态、实际成本与依赖条件形成新缺口才可能重开算法。一个第三方搜索结果描述“recoverability-aware healing”，未取得对应原文，**仅列未完成查重风险，不将其机制当已核实事实**。不因相近工作直接否定问题，但新方案须逐项对照。

vLLM官方Git HEAD经ls-remote核实为f3f8f016d7b1830127b03bf77dcc6294577a914a，读取两份锁定文件：ssd_combined.py接受实际dstate形状并显式检查B/C/initial-state维度；single_type_kv_cache_manager.py已有shared-prefix、copy-on-write和边界offload记账。selective_state_update路径访问失败保留；不能把两文件阅读当完整vLLM复现。API失败与Git身份核实是不同事实。

后续已取得上述线索原文：[What Breaks and What Comes Back](https://arxiv.org/html/2611.00877)已经研究功能恢复曲线/小pilot分配，并指出计入pilot成本后更长均匀训练很强；[Pre/Post-Recovery Selection v2](https://arxiv.org/html/2611.35558)已比较恢复前后结构选择信号和短恢复代理。因此恢复成本、短pilot代理或结构选型本身不新，C的创新风险上调，最终排在B之后。必须加入“短恢复后的验证功能”选择、均匀更长训练且计入全部pilot成本，而非只与原静态Gradient比较。该结论来自原文，替代前面仅搜索线索的不确定状态。

## 交付前版本复核

[SPARE最新v3（2026-11-30）](https://arxiv.org/html/2611.07552v3)已直接核读：固定状态统计PCA、层/Head异构与统一秩、紧凑空间直接读写，实验为两个混合模型。此前保留的v1快照不改写；v3进一步强化A的普通投影/分配/执行组合已有重叠的判断。本轮未复现其吞吐数字，亦不把混合架构数字与纯Mamba2 pilot直接比较。[SpecLA原文](https://arxiv.org/abs/2607.16673)仍为v1，已包含compact factors和接受状态恢复；B新贡献必须来自长期分支/SLO缺口，而非该因子机制。
