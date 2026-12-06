# 文献与创新性复核（2026-12-06）

本轮实际检索语言/记忆/延迟查询与Head剪枝、层预算、输入驱动状态重要性。主结论来自作者原文与官方代码；下表“继承”指此前已审核入口，不伪称本轮完整复现。没有把不同压缩粒度混为相同预算方法。

|工作与来源|粒度/相关机制|对本轮的约束|
|---|---|---|
|[MatMamba](https://arxiv.org/abs/2410.06718)，[官方](https://github.com/GenRobo/MatMamba)|嵌套inner宽度联合训练、参数前缀，官方130M为64×24；本项目24×64|训练嵌套能力与普通LoRA剪枝不同；不把官方50%记忆保持归因于单一排序因素|
|[ElastiLM官方](https://github.com/yinwangsong/ElastiLM)，继承旧Phase13–24|Anchor层、结构同步、重要性重排和弹性子模型|Gradient＋Anchor必须是强基线；再次提出Anchor/前缀本身不新|
|[SparseSSM](https://arxiv.org/abs/2506.09613)，[官方](https://github.com/CFinTech/SparseSSM)|OBS二阶、跨时间Hessian信息、权重稀疏/组件敏感性|不是现成的Mamba2 Head延迟查询基线；官方完整依赖与架构适配未复现，不能把简单Taylor改名SparseSSM|
|[GHOST，ICML2026](https://proceedings.mlr.press/v306/menezes26a.html)，[官方](https://github.com/Menezmic21/mamba2_ghost)|group×SSM state坐标；状态输入能量与C读出能量乘积|官方ghost.py 116–143/368–391：sqrt(Ein)×sqrt(Eout)，按group/state筛选。post-norm Head能量只是代理，既不是公式等价，也不是官方复现|
|[Balanced State Subspaces v2](https://arxiv.org/html/2610.36617v2)|旋转状态子空间BASS、SPAR层rank分配、SPAR-R检索保护|§6.3与附录F已直接报告相近PPL但大幅不同的召回、少数层承载关联记忆；这是本轮最直接竞争。不能把“记忆和语言重要性不同”或“保护少数记忆层”当首创。未核实完整作者代码，不以本文数字填入本地实验表|
|[CompreSSM v4，ICLR2026](https://arxiv.org/html/2510.02823v4)，[作者实现](https://github.com/phnazari/compreSSMamba)|训练中平衡截断、状态维度压缩|控制理论＋压缩训练已有；不是Head删选或共享宽度执行的直接复现。本轮该仓库main API未成功，保留核查限制|
|[LAST](https://arxiv.org/abs/2411.02824)，[官方](https://github.com/msgwak/LAST)|层自适应状态坐标剪枝、系统能量/H∞工具|层重要性预算与State范数不足已有先例|
|[Exact Instrument / Input-driven Migration](https://arxiv.org/html/2607.11796)，[官方](https://github.com/isrlab/selective-layer-audit)|逐mode的精确局部输出分解与输入相关状态利用率；Mamba2只在pre-norm分解|输入相关重要性与因果剪枝的边界已被研究，不能把post-norm gate导数解释成SSM状态mode的精确全模型因果贡献|
|[Mamba-Shedder](https://aclanthology.org/2025.naacl-long.195/)|物理层/SSM/混合组件压缩|实际压缩已有，不以参数减少直接声称GPU加速|
|[Group-aware SSM Pruning，NeurIPS2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/b2438954d8c3cad59b3ef433b5c15072-Abstract-Conference.html)|混合架构group合法重排、宽深剪枝|共享B/C约束和结构一致性是正确性要求，不是本轮创新|
|[SSM PEFT / SDT](https://arxiv.org/abs/2410.09016)，[State-offset Tuning，ACL2025](https://aclanthology.org/2025.acl-short.36/)|选择性微调与状态偏置；[后者官方](https://github.com/furiosa-ai/ssm-state-tuning)|普通LoRA、记忆混合、状态L2、加参数族微调本身不足以成为贡献|
|[Star Elastic](https://arxiv.org/html/2605.07182v1)，[Nemotron Elastic](https://arxiv.org/html/2511.16664v1)|多预算训练、结构约束；Star附录D直接cache移植|不能声称首次跨宽度状态兼容；大混合模型与小纯Mamba2、所保留Head/Layer与训练条件须分开|
|[CHASE v2](https://arxiv.org/html/2607.10110v2)，[ReplaySSM](https://arxiv.org/html/2610.13778v1)|动态缓存缺口适配；固定轨迹checkpoint＋输入重放与状态I/O|cache-hole、训练适配、精确局部重放已有；不能把普通缺失状态或重放命名为新贡献|
|[Quamba2，ICML2025](https://proceedings.mlr.press/v267/chiang25a.html)|模型/激活/状态量化及实际kernel效率|共享FP32布局仅能证明少副本；没有量化Full强基线，不能声称部署Pareto最优|

## 本轮固定源码

GHOST：`7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e`（API重新核实；阅读`src/compressor/ghost.py`）。SparseSSM：`1a71e7f25d8791e4be045b19e62a721d5834ac92`（master API核实）；Input-driven Audit：`9c77aabf470c514a531bd8b714f1ae7f36f70049`（main API核实）。MatMamba继承`3233d4c7e7652ec13f203eb7b03f339c181660f6`；其官方实现已在3D实际加载并验收。完整复现状态、Head代理、未运行参考严格分开。

## 可检验但尚不构成创新的范围

同一种Head读出干预下，比较普通语言与延迟查询的功能重要性，并用合法物理删除验证可迁移性；进一步区分Head选择、层预算、归一化耦合和训练目标。若只能重复BASS/SPAR已有的层记忆敏感现象，应定位为诊断复现，而非新的重要性算法。只有等预算独立确认、强Anchor/训练基线及真实资源账本出现未被覆盖的收益，才值得进一步研究。

检索不能证明不存在其他相同方法。GHOST的状态坐标与本项目Head粒度不同，不可直接拿其50% state维度与83% Head质量比较；能量Head代理只是弱机制参考，缺少官方状态维度/二阶强基线时必须限制算法优越性主张。
