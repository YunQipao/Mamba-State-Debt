# 2023–2026 文献与代码核查

核查日为2026-12-04。论文结果属于作者自报条件，不能与本项目的A100/小模型直接拼成性能表。作者源码读取属于机制审查，不意味着复现整篇论文。继承已锁定的六个源码入口见 [Phase4R 来源](../../research-redesign/literature-sources.json)，本轮重点补查训练后移植、低精度、Graph与缓存工程。

|工作及状态|原文或作者实现的关键条件|对当前候选的约束|
|---|---|---|
|MatMamba，2024预印本|联合训练多宽度子模型；已有官方权重/嵌套推理代码|不能把冻结Mamba2事后裁剪代表其训练后质量。参数连续切片和nested width已解决。 [论文](https://arxiv.org/abs/2410.06718) · [作者源码](https://github.com/GenRobo/MatMamba/blob/3233d4c7e7652ec13f203eb7b03f339c181660f6/matmamba/mamba2.py)|
|ElastiLM，MobiCom2025|Transformer神经元重排、模型/提示双维弹性，COTS手机与trace评价|Anchor与排列一致性、预算调度已有直接先例。SSM持续状态的历史条件才是新增问题。 [作者论文](https://xumengwei.github.io/files/MobiCom25-ElastiLM.pdf) · [官方仓库](https://github.com/yinwangsong/ElastiLM)|
|SparseSSM，ICML2026|OBS近似二阶剪枝、跨时间状态敏感性、支持结构稀疏|单一重要性排序或物理head删除不足以形成新算法。 [会议原文](https://proceedings.mlr.press/v306/tuo26a.html)|
|Mamba-Shedder，NAACL2025|选择性SSM的部署前物理压缩，多个结构轴|需要新增同请求时间变化、完整状态恢复和同优化比较。 [论文](https://arxiv.org/abs/2501.17088) · [作者实现](https://github.com/IntelLabs/Hardware-Aware-Automated-Machine-Learning/tree/main/Mamba-Shedder)|
|PerfMamba，Bench2025录用（作者声明）|长序列Mamba1/2资源剖析与低活跃状态剪枝|性能边界需要控制decode、batch和CPU驱动，不能仅重新提出剖析/剪枝。 [原文](https://arxiv.org/abs/2511.22849)|
|Mamba2/SSD，ICML2024|等价的递归与分块scan，带初态重算可并行|后缀恢复建立在已有原语上，创新必须来自如何确定边界与何时值得保存它。 [原文](https://arxiv.org/abs/2405.21060) · [作者代码](https://github.com/state-spaces/mamba)|
|Mamba3，ICLR2026|更高阶离散化、复数状态、MIMO，inference-first结构|Mamba2实数标量的恢复/缩宽契约不可直接外推。首轮不下载新模型，后续应单独验收状态代数。 [作者说明](https://pli.dais.princeton.edu/blog/2026/mamba-3-improved-sequence-modeling-using-state-space-principles) · [论文](https://arxiv.org/abs/2603.15569)|
|ReplaySSM，2026预印本|存SSM建状态输入、周期checkpoint、同轨迹重放，标准/投机decode|input replay、减少写回和rollback都高度竞争。 [论文](https://arxiv.org/abs/2610.13778) · [锁定作者源码](https://github.com/Johnny-Liou/ReplaySSM/blob/73a9592e9d8a2268620e8883a82f5cec7442ed36/emulation/mamba2_replay.py)|
|CHASE v2，2026预印本|循环深度跳过造成cache hole，再继续训练适配|不能将普通状态缺失重新命名为新发现。未经训练冻结head切换与其实验需分列。 [原文](https://arxiv.org/abs/2607.10110v2)|
|Star Elastic / Nemotron Elastic，2026/2025预印本|训练多预算混合模型，Star附录D直接研究窄→宽cache移植|兼容性研究必须覆盖训练过的弹性模型，不能仅以未训练小模型的失配反驳作者结果。 [Star原文](https://arxiv.org/html/2605.07182v1) · [Nemotron原文](https://arxiv.org/html/2511.16664v1)|
|Marconi，MLSys2025|hybrid前缀缓存的准入/驱逐，全层前缀依赖，真实服务工作负载|普通cache key、收益/字节比和冷热管理已被覆盖。 [论文](https://arxiv.org/abs/2411.19379v3) · [锁定作者实现](https://github.com/ruipeterpan/marconi/blob/08016617b1524e6bf6ac29b680641cc945bda7f0/radix_cache_hybrid.py)|
|Quamba2，ICML2025，arXiv v4|Mamba1/2的W8A8/W4A8/W4A16，排序聚类与B/C分组，8B多平台结果|本项目INT8 checkpoint只是状态机制基线，不能冒充官方全模型PTQ。 [论文](https://arxiv.org/abs/2503.22879v4) · [作者仓库](https://github.com/enyac-group/Quamba)|
|Q-Mamba，Findings ACL2025|后训练量化和blockwise重构，多模型/生成任务|当前公开搜索的同名仓库可能是另一任务，未确认本论文可运行作者实现。 [会议原文](https://aclanthology.org/2025.findings-acl.551/)|
|Sparse Prefix、HiState、PrefixChain，2026预印本|稀疏checkpoint最优放置、agent分层状态缓存、低秩/量化checkpoint链|“少存按需重构”与通用压缩链已直接撞车。 [Sparse Prefix](https://arxiv.org/abs/2605.05219) · [HiState](https://arxiv.org/abs/2610.41508) · [PrefixChain](https://arxiv.org/abs/2611.40264)|
|LayerSkip、MambaDrafters、SpecMamba|早退自投机、Mamba草稿器或硬件rollback|草稿窄模型加全宽验证是已有范式，必须有接受率与状态回退真实成本。 [LayerSkip](https://arxiv.org/abs/2404.16710) · [MambaDrafters](https://arxiv.org/abs/2506.01206) · [SpecMamba](https://arxiv.org/abs/2509.19873)|
|CacheBlend，arXiv v3（2025）|Transformer RAG非前缀KV复用，选择少量token重算并流水化取缓存|不是SSM恢复复现；选择性依赖修正和存取成本分析已有先例。 [原文](https://arxiv.org/abs/2405.16444v3)|
|GHOST、Balanced State Subspaces|可控/可观测性、读出相关压缩和状态预算|“低范数不等于无害”与readout统计已有基础，潜在新增是前史干预的未来质量代价。 [GHOST](https://proceedings.mlr.press/v306/menezes26a.html) · [BASS](https://arxiv.org/abs/2610.36617v2)|

## 当前部署原语与工程限制

FlashInfer的Mamba接口支持单/多token状态更新、状态索引、量化scale、缓存步数与接受token数量。SSD/Conv/Replay物化也已列入作者API。不能把多步状态缓存、接受前缀回退或Graph本身认定为本项目创新。实际调用须检查GPU架构和版本，当前实验沿用经过验收的Triton实现。[官方API](https://docs.flashinfer.ai/generated/flashinfer.mamba.selective_state_update.html) · [Mamba API目录](https://docs.flashinfer.ai/api/mamba.html)

NVIDIA的CUDA Graph指南指出小算子队列可能受CPU launch影响，支持在固定执行上下文捕获；Megatron推理文档明确hybrid Mamba支持chunked prefill、prefix caching和CUDA Graph。当前单步图只验证本项目固定缓存布局，不能当作vLLM/TensorRT-LLM的完整serving复现。[官方Graph指南](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/performance/optimization.html) · [Megatron推理文档](https://docs.nvidia.com/megatron-core/developer-guide/0.20.0/mcore-inference-user-guide.html) · [TensorRT-LLM后端](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2590/user-guide/docs/tensorrtllm_backend/README.html)

vLLM官方ReplaySSM与FlashStates提案已经处理状态物化和匹配边界。工程提案与已发表性能结论分别标识。[ReplaySSM RFC](https://github.com/vllm-project/vllm/issues/49232) · [FlashStates RFC](https://github.com/vllm-project/vllm/issues/68762)

## 创新空间的暂定判断

普通重排、Graph、token重算、局部重放、通用量化/冷热迁移、自投机组合都已有直接先例。值得进一步证伪的是：同token不同计算前史下可共享的状态边界，以及实际部署预算如何约束这种共享。受保护上游使后缀精确恢复的充分条件属于确定性计算的直接推论，实验能说明成本，但它本身也不能包装为新定理。真正的方法贡献须在新独立输入和强同优化基线上给出优势。

本轮新锁定的ElastiLM与Quamba源码commit、路径和Git blob见[来源清单](literature_code_manifest.json)。ElastiLM Anchor脚本用LLaMA7B FP16、10个BookCorpus样本逐层删除后loss排序；Quamba的TPOT实现已使用CUDA Graph与输入拷贝。因此Graph加速不能被宣称为新方法。PerfMamba的arXiv comments注明Bench2025录用，与正式会议页面核验层级不同。

Star Elastic附录D在训练后Nano v2家族中做6B→12B缓存移植并报告状态余弦和GSM8k。其结论是任务级可用性，不是所有层状态数学相等；本项目需要针对训练模型的新证据才能提出超出该结果的命题。
