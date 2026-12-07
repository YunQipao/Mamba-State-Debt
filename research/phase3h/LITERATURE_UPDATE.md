# Phase 3H 文献与竞争机制核查（2026-12-07）

本轮重新打开原文/作者页面，并检索“computation/memory decoupling”“state capacity”“dynamic compression”等组合；搜索未找到相同实验，并不证明全领域首创。论文版本/代码锁沿用G，执行前不升级依赖。H只研究固定坐标/子空间及已存在的恢复机制。

|原始来源及所核版本|已有机制与本轮边界|
|---|---|
|[GHOST，ICML2026作者页面](https://proceedings.mlr.press/v306/menezes26a.html)，[官方仓库](https://github.com/Menezmic21/mamba2_ghost)，G锁7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e|分组、输出相关的状态坐标选择和物理截断是强基线。H不重命名它；固定GHOST112选择，新数据核查功能。G执行的是作者组件FP32适配，非原环境全部实验复现。|
|[Balanced State Subspaces v2，2026-11-08](https://arxiv.org/html/2610.36617v2)|论文已有正交变换、谱秩分配和检索保护；保持Full投影/直接路径与低维状态并存并非H新算法。H继承G的Δ加权共享组Gramian假设、固定层集合；从padding变成实际紧凑缓存属于工程基线补齐。检查的原文与搜索未找到可运行作者仓库，不声称作者代码复现。|
|[SinkState v1](https://arxiv.org/html/2611.14246v1)|在线递归矩阵SVD、CPU合并和服务系统说明动态低秩已有强先例；固定N轴子空间与其矩阵双轴分解不同，但不足以自动构成创新。H不开发动态SVD，不领取其服务结果。|
|[ReplaySSM v1](https://arxiv.org/html/2610.13778v1)|已将输出计算与周期性checkpoint更新分离，缓存SSM输入并摊销状态写入。不能宣称“计算/记忆解耦”这个宽泛概念首次提出。H检验丢弃prefix与漏写gap及跨层输入变化的不同后果；精确局部重放不是新贡献。|
|[Mamba2/SSD](https://arxiv.org/abs/2405.21060)，[官方代码](https://github.com/state-spaces/mamba)|Head内标量A使固定Q与局部衰减相容；保留坐标递归一致是代数性质。D绕过SSM但仍依赖Conv/上游，不能叫无历史路径。H不改动原CUDA数值补丁。|
|[Recall Scaling Laws v2，2026-11-23](https://arxiv.org/abs/2609.07681)|关联记忆的容量/检索分析已存在。H固定四事实、延迟及新实体，属于有限机制诊断，不是新的scaling law或理论验证。|
|[CompreSSM v4，ICLR2026](https://arxiv.org/abs/2510.02823)，[作者仓库](https://github.com/camail-official/compressm)|训练期控制理论压缩已有先例；G代码锁2910a88a273004e624351788126736aede7ab81f。H不训练、不宣称复现其Mamba1/分类配方。|
|[Input-driven State Migration v2](https://arxiv.org/abs/2607.11796)，[Residual Streams Read, Recurrent States Remember](https://arxiv.org/abs/2609.32102)|精确状态使用测量、输入驱动迁移与递归/残差功能区分已有研究。普通patching、D开关、状态擦除不自动是新机制；H若只有这些观察，停止新算法主张。|

## 可保留与须淘汰的贡献候选

可保留的是严格等实际Token/状态预算下，区分“即时读出路径变化”和“递归容量变化”的**定量、跨模型反事实边界**，以及prefix/gap不同信息条件的功能证据。它仍需本轮独立确认，不能用G四篇探索当确认，也不能把局部精确等同于全轨迹精确。

须淘汰：普通低秩、保留D、固定层保护、紧凑内存、checkpoint+replay或其简单组合的新颖性主张。若已存在的保护层BASS满足质量/资源点，本轮以强基线复核结束，不再提出新状态压缩方法。没有同质量测量时，机制证据与系统收益分别判定。

官方代码HEAD只读核查：GHOST仍为7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e；ReplaySSM官方仓库[Johnny-Liou/ReplaySSM](https://github.com/Johnny-Liou/ReplaySSM)为73a9592e9d8a2268620e8883a82f5cec7442ed36；Mamba官方HEAD为e9594ce1c732d97440f0332fdc43170a2294dbfa。本轮不升级执行库，实际2.3.2.post1与执行模块/补丁SHA以各run provenance为准，官方最新HEAD不是本轮运行来源。ReplaySSM不是只在验证后重放：其checkpoint+buffer本身就是状态表示、非flush输出不写全部状态；H诊断的记录层输入+完整局部扫描不能冒充其高效serving实现或成本。

已逐文件检查上述ReplaySSM提交的emulation/mamba2_replay.py、replayssm_config.py、output-only Triton kernel及standard-decode测试；SHA见REPLAY_SOURCE_LOCK.json。原实现分别读取checkpoint和缓存x/dt/B，在flush才重写状态，并按硬件选择tile。H的Full层输入日志重放不是该kernel，不把Python诊断成本当其强serving基线；未安装该vLLM fork或报告其复现成绩。

本轮结果后的创新性判断：两模型的独立路径控制支持定量机制边界，不能据此领取架构或压缩算法首创；固定既有保护Full层112已通过新联合质量确认，进一步普通状态排序仍NO-GO。与ReplaySSM输出/checkpoint更新解耦的区别在于本轮固定实际轨迹下的反事实质量分解，而非更快的状态I/O方案。是否可形成独立论文为CONDITIONAL GO，需质量匹配控制及对上述已有机制的新增解释力。不得把本轮微基准称作者serving复现。
