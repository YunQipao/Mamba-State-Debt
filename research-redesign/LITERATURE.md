# Phase 4R 文献与创新边界

核查时间 2026-12-04；重点覆盖 2024–2026，CALM 作为更早的必要前驱。实际检索、阅读原文方法/实验部分与可获取的作者代码；代码只做机制审查，没有宣称完整复现。版本和可定位源码锁定见 literature-sources.json。未找到可验证作者代码的条目标“未核实”，不等于断言作者没有发布。论文自报性能不与本项目 A100 数值直接拼表。

## 主要竞争工作

|工作、核查版本/状态|已经解决的内容|对本项目的限制及仍可问的问题|
|[MatMamba](https://arxiv.org/abs/2410.06718v1)，2024 预印本；作者实现已核查|嵌套宽度联合训练、参数切片、按层 mix-and-match|“多宽度”与“不同历史下共享状态可互换”须区别；仅做多宽度蒸馏没有足够区别。应比较同一当前宽度、不同前史的动态状态与未来输出|
|[CHASE](https://arxiv.org/abs/2607.10110v2)，2026 预印本|动态深度造成历史缓存缺口及训练适配；参见§3.2|普通 cache hole、训练适配和策略选择已有直接先例。潜在区别只能是宽度共享坐标的历史兼容目标和对未来质量的受控分解，不能仅换称“债务”|
|[ReplaySSM](https://arxiv.org/abs/2610.13778v1)，2026 预印本；作者代码已核查|checkpoint 加局部投影输入重放、输出路径与状态写回分离、状态 I/O 和数值精度设计|局部精确重放与按需写回已经存在。本项目候选只能处理其固定输入假设外的跨层轨迹兼容，且必须与其高效 kernel 比较，不能只赢 Python 循环|
|[Marconi](https://arxiv.org/abs/2411.19379v3)，MLSys 2025|混合模型前缀缓存、选择性准入、按计算收益驱逐；需要层间一致前缀|全层同前缀的依赖问题已经明确。可研究宽度/历史版本不同的共享合法性，普通 token-prefix 树本身不新|
|[Sparse Prefix Caching](https://arxiv.org/abs/2605.05219)，2026 预印本；作者仓库已核查|精确 recurrent checkpoint 的稀疏放置与分布相关动态规划，平衡/块间隔等强对照|普通“少存、需要时重算”和最优 checkpoint 间隔已高度撞车。代码有模拟配置与真实 layer-group 计时，要区分完整服务验证|
|[HiState](https://arxiv.org/abs/2610.41508v1)，2026 预印本；作者代码未核实|agent 场景 GPU/CPU 分层状态缓存、重算成本与 checkpoint 管理|通用冷热迁移和成本感知驻留不宜新立题；需证明跨宽度依赖带来的额外问题和实际资源收益|
|[PrefixChain](https://arxiv.org/abs/2611.40264v1)，2026 预印本；作者代码未核实|相邻状态的低秩残差、量化链和 head 敏感性分配，包含 GDN/KDA 混合模型|状态差分、head 重要性和逐层预算不新。可比工作负载/状态轴不同不能自动构成创新|
|[GHOST](https://proceedings.mlr.press/v306/menezes26a.html)，ICML 2026；作者代码已核查|按可控性/可观测性统计进行分组状态坐标筛选，包含有限窗口研究|“状态范数不等于输出价值”和有限窗口敏感性已被研究。仅把能量改成 readout-weighted 分数不够|
|[Balanced State Subspaces](https://arxiv.org/abs/2610.36617v2)，2026 预印本；作者代码未核实|平衡子空间压缩、按层预算及检索感知预算；区分状态能量和输出方向|低秩近似、谱重要性和检索保护预算已有强竞争。新问题必须定位到跨宽度历史、非线性传播及可验证的未来损失|
|[CALM](https://arxiv.org/abs/2207.07061)，NeurIPS 2022|自适应深度、缺失历史表征处理、文本级风险控制|风险感知计算不是新概念；需要历史约束和 SSM 持久状态的特有困难|
|[LayerSkip](https://arxiv.org/abs/2404.16710)，ACL 2024；作者代码已核查|训练早退、自投机、共享激活与批量验证|用窄模型草稿、全模型验证属于已有范式，需实测接受率与同优化验证成本|
|[SpecMamba](https://arxiv.org/abs/2509.19873)，2025 预印本|Mamba 投机/回退、硬件数据流及缓存处理|简单回滚 FIFO 或 Mamba 投机不新；FPGA 与本 A100 测量不能直接互证|
|[MambaDrafters](https://arxiv.org/abs/2506.01206)，Findings EMNLP 2025|用 Mamba 草稿器进行投机推理|不能把草稿器换为子宽度就视为实质贡献|
|[Mamba2 / SSD](https://arxiv.org/abs/2405.21060)，ICML 2024|递归/结构化对偶和分块 scan|精确 gap 重算便宜是已有原语的结果；本项目提供其对恢复收益空间的公平实证|
|[Star Elastic](https://arxiv.org/html/2605.07182v1)，2026 预印本；及 [Nemotron Elastic](https://arxiv.org/html/2511.16664v1)，2025 预印本|多预算训练、结构约束；Star Elastic §3及附录D直接测试窄→宽 cache 移植与 GSM8k 质量|这是比 MatMamba 更直接的竞争者。它报告共享 SSM 高余弦与较小任务差异，主时延仍计入重算。跨宽度共享和训练兼容不能声称首次；本项目未训练小模型的反例不能否定其训练后大混合模型结论|
|[Elastic Selective Spectral Hybrids](https://arxiv.org/html/2609.32486v2)，2026 预印本|选择性谱混合、联合多容量训练、真实导出与 fused decode|静态容量训练/导出已充分竞争，需考察动态前史而非重新提出 train-once/export-many|
|[CompreSSM](https://arxiv.org/html/2510.02823v4)，ICLR 2026；[Mamba 作者代码](https://github.com/phnazari/compreSSMamba)|训练中平衡截断、选择性 SSM 的近似 LTI 处理与实测|“用控制理论指导压缩/训练”已有直接先例，训练期缩状态不是新的候选机制|
|[Activation Subspace Bottlenecks](https://proceedings.mlr.press/v306/mohan26a.html)，ICML 2026|SSM 激活子空间的机制解释与干预|低秩、读出方向与机制解释也有独立竞争，必须研究历史切换特有的任务后果|

## 代码审查入口

* MatMamba `3233d4c`：`matmamba/mamba2.py`，嵌套维度、投影和缓存布局；该作者修复提交涉及 nested inference。入口 [固定源码](https://github.com/GenRobo/MatMamba/blob/3233d4c7e7652ec13f203eb7b03f339c181660f6/matmamba/mamba2.py)。
* ReplaySSM `73a9592`：`emulation/mamba2_replay.py`、`vllm/model_executor/layers/mamba/ops/*replayssm*` 和 CUDA 等价测试；独立高/低精度状态与输入缓存。入口 [固定源码](https://github.com/Johnny-Liou/ReplaySSM/blob/73a9592e9d8a2268620e8883a82f5cec7442ed36/emulation/mamba2_replay.py)。
* Marconi `0801661`：`radix_cache_hybrid.py`、`policy_exploration.py`；策略/trace 原型不是本项目模型的直接 kernel。[固定源码](https://github.com/ruipeterpan/marconi/blob/08016617b1524e6bf6ac29b680641cc945bda7f0/radix_cache_hybrid.py)。
* Sparse Prefix `d3050d4`：`spase_cache/strategies.py`、`checkpoint_cache.py` 和 `scripts/benchmark_e2e.py`；不能把 dry-run 时间当实测。[固定源码](https://github.com/arabel1a/sparse-prefix-caching/blob/d3050d44ed9d878c396cf3fcf632d63743ffed5b/spase_cache/strategies.py)。
* GHOST `7e58ec7`：`src/compressor/ghost.py` 的输入/输出统计；仓库也包含其他裁剪强基线。[固定源码](https://github.com/Menezmic21/mamba2_ghost/blob/7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e/src/compressor/ghost.py)。
* LayerSkip `494752e`：`self_speculation/self_speculation_generator.py` 草稿、余层验证及 cache crop。[固定源码](https://github.com/facebookresearch/LayerSkip/blob/494752e5fbb0a82989f6cb384841684b1c2ef5c3/self_speculation/self_speculation_generator.py)。

## 实质创新核查结论

没有找到上述原文对本项目 A/L/F 定义、相同当前宽度的前史干预与尾层边界的同一整套实验；这是检索范围内的观察，不能证明世界范围的“首次”。跨层误差会传播、局部精确不蕴含全局精确、完整重算能修复固定 token 状态，均有明确已有理论或系统背景。

可争取的贡献应是新的、可证伪的命题：**兼容的是输入历史和未来读出，而非同名状态坐标；这种兼容要求如何限制资源节省。** 若后续只重复“存在误差”或给已有方法换名称，应停止该投稿主张。

Star Elastic 尤其改变了方向优先级：需要检验其训练后的移植经验在何种历史长度、任务和切换位置成立，再讨论额外兼容约束是否必要。平均余弦很高不构成任意任务的等质量保证；反过来，本项目小模型未训练的损失也不构成对作者实验的反证。作者论文指向 Megatron-LM/NeMo-Skills，但本轮没有核实可独立复现附录D的专门固定脚本，因此不声称完成其官方复现。最新 [vLLM SPARE RFC](https://github.com/vllm-project/vllm/issues/69854) 还显示紧凑低秩 recurrent state 已有工程推进；该条是作者实现提案，不是已发表结论。
