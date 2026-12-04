# Phase 3B-0 相关工作核查

- ReplaySSM（arXiv:2610.13778 v1）以 checkpoint 与有限近期 SSM 输入重建同轨迹状态。输入已存在是精确重放的前提，复用不解决缩窄上游改变隐状态的问题。作者代码和服务集成以 [ReplaySSM](https://github.com/Johnny-Liou/ReplaySSM) 为准。[论文](https://arxiv.org/abs/2610.13778)
- CHASE（arXiv:2607.10110 v2）研究 loop 级退出造成 Conv/SSM 缓存缺失及继续训练适配。未核实可直接运行的作者实现。本实验为冻结权重的 head-width 干预，并保持完整 Conv 历史。[论文 v2](https://arxiv.org/abs/2607.10110v2)
- Mamba2/SSD（arXiv:2405.21060 v1）提供带初态的 chunkwise SSD。当前沿用审核后的精度绑定，并以第二阶段公式和第三阶段 A0 的逐步路径校验新接口。[论文](https://arxiv.org/abs/2405.21060) · [官方代码](https://github.com/state-spaces/mamba)
- MatMamba（arXiv:2410.06718 v1）训练可嵌套宽度，适合静态宽度可用性对照。它不提供本实验已发生切换后的全宽反事实轨迹。[论文](https://arxiv.org/abs/2410.06718) · [官方代码](https://github.com/GenRobo/MatMamba)
- CacheBlend（arXiv:2405.16444 v3）选择部分 token 重计算以融合 RAG 的非连续 Transformer KV 历史。可参考质量、恢复与端到端开销的核算，KV 拼接并不等同于 SSM 递归初态恢复。[论文](https://arxiv.org/abs/2405.16444) · [LMCache 实现](https://github.com/LMCache/LMCache) · [文档](https://docs.lmcache.ai/kv_cache_optimizations/cacheblend.html)
- SuffixReplay（arXiv:2609.33477）以已存近期锚点近似前缀状态，直接限制“有限后缀重放”作为创新主张。FrontierReplay（arXiv:2611.26020）以在线保存的短段真实层输入做跨层状态重放，限制“高效精确重放”作为创新主张。它们与 ReplaySSM 的原假设均不能直接消除输入被缩宽改变的反事实差别。[SuffixReplay](https://arxiv.org/abs/2609.33477) · [FrontierReplay](https://arxiv.org/abs/2611.26020)

阶段证据应限定为：在已验收的 head 切换和给定任务上，冻结上游局部输入后哪些误差仍存在、恢复需要何种信息，以及现有简单方案的质量与可测成本。现有重放、后缀截断、checkpoint 使用及分块扫描均属于参考实现。
