# Phase 3I 文献与可发表性查重（2026-12-08）

以论文原文、作者页面和作者代码为依据；仅检索未发现相同实验不证明首创。官方HTML快照和有限代码文件保存于私有assets/phase3i/sources，版本/SHA见LITERATURE_SOURCE_LOCK.json。没有安装作者环境或冒充完整复现，沿用项目已验收运行代码与数值补丁。

|工作/原始来源|已解决或明确指出的机制|本项目可检验的窄增量|尚缺证据与创新风险|
|---|---|---|---|
|[Mamba Knockout，ACL2025](https://arxiv.org/html/2505.24244)，[作者代码](https://github.com/nirendy/mamba-knockout)|Mamba1/2跨Token信息流、窗口/层位置和特征消融；论文也承认干预本身可能造成非生态损坏。|短暂干预后恢复相同Full路径，独立确认gap NLL匹配下的未来差异。|普通Head/路径消融、层差异和“不同干预不同影响”均不新；必须排除一般损坏程度。|
|[Locating and Editing，COLM2024](https://arxiv.org/html/2404.03646)，[作者页面](https://romba.baulab.info/)，[代码](https://github.com/arnab-api/romba)|Clean/Corrupted/Patch、Conv/SSM/Gate信息流及编辑已经建立；SiLU使跨Token归因不直接等同线性注意力。|固定实际Token、局部重放/完整反事实分开，评价恢复后的持久功能。|不能认领因果追踪、事实传递或局部恢复首次发现；新关系模板只是验证。|
|[Mamba2/SSD](https://arxiv.org/html/2405.21060)，[官方代码](https://github.com/state-spaces/mamba)|标量Head衰减、结构化scan、D与Norm/多头架构。|用已知方程定义可证伪的匹配与预测测试。|固定Q交换性和递推展开属于已知代数，不是新定理。|
|[GHOST，ICML2026](https://proceedings.mlr.press/v306/menezes26a.html)，[代码](https://github.com/Menezmic21/mamba2_ghost)|前向可控/可观测统计的输出感知状态选择与物理截断。|作为已有状态压缩强基线，不改选点。|状态范数/输出能量不等于新重要性，本轮不开发排序。|
|[BASS/SPAR-R v2，2026-11-08](https://arxiv.org/html/2610.36617v2)|固定子空间、谱秩分配及检索保护层，包含等预算状态量化对照。|比较Head与Dimension临时历史改变；112功能点直接继承。|低秩、层保护、检索保持和紧凑缓存本身已被覆盖；不能以H112通过当新算法。未核实可运行作者仓库，仍为公式级适配。|
|[SinkState v1](https://arxiv.org/html/2611.14246v1)|在线低秩状态、缓冲写入、CPU合并及服务系统。|本轮只作系统主张边界，不重做服务。|动态秩/状态容量管理已有强先例，不能从12%缓存下降推并发收益。|
|[ReplaySSM v1](https://arxiv.org/html/2610.13778v1)，[代码](https://github.com/Johnny-Liou/ReplaySSM)|checkpoint+输入缓存、输出与状态写入解耦；附录C.6已有误差衰减/累加及低精度读出与递归误差区别。|比较实际局部轨迹和跨层Full反事实，及相同gap NLL时未来功能。|普通重放、误差递推展开及计算/记忆解耦不新；I诊断不是其优化serving复现。|
|[Input-driven State Migration v2，2026-08-11](https://arxiv.org/html/2607.11796v2)，[代码](https://github.com/isrlab/selective-layer-audit)|精确层内mode输出分解，冻结B/C/delta及能量匹配；明确剪枝改变下游输入，局部恒等式不跨层组合。|如果I通过，新增范围仅为**独立gap质量匹配后的未来窗口效应与预测增量**。|跨层输入变化和写入/读出不同作用已被明确讨论；不能将F/L/A恒等式包装成新解释理论。其Mamba2精确性只到pre-Norm，I也必须尊重Norm耦合。|
|[Residual Streams Read, Recurrent States Remember，arXiv v1](https://arxiv.org/html/2609.32102v1)|状态/残差的当前读出与跨时间功能区分、干预方向/剂量、重放数值资格和任务依赖已经研究。|质量匹配后暂时弹性历史的未来效应，不是新的储存/读出分工主张。|“可读不等于可用”、方向/幅度差异均不新。缺少公共作者实现；不得称完整复现。|

## 版本与可访问性限制

作者仓库快照：Knockout cf8f74190e2aae295f5d8a77b99fd85b56e8497a；ROMBA dfc09d453edeb6926cbe76084bf05a1b8a45e3b3；Migration 9c77aabf470c514a531bd8b714f1ae7f36f70049；GHOST7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e；Replay73a9592e9d8a2268620e8883a82f5cec7442ed36。后两者与H锁一致。只读取代码，不升级实际mamba_ssm2.3.2.post1。

Residual的arXiv官方页面只列v1；搜索发现其[OpenReview页面](https://openreview.net/forum?id=zaTTfwGdRw)可能有较新修订，原站要求浏览器验证、官方公开API返回403。第三方镜像声称增加了剂量匹配和多问题实验，本轮**不把镜像转述当已核实原文**，也不因无法读取而断言对方未覆盖。最新版差异未完成独立核查，是任何“首次质量匹配/未来功能”的额外创新性风险，不能略去后直接判论文GO。

## 判定框架

已知机制：递归线性分解、输出/状态通路区分、cross-layer输入变化、不同方向的干预效应、固定子空间压缩、精确重放。新候选证据只有：在预注册质量/缓存支持区间内，恢复相同当前路径后仍有实际未来损失；并且可用受控状态/写入/读出指标在独立文档上超越gap损失、KL、状态L2、层位置与配置平均值，且功能/模型可迁移。

即便这组证据成立，也只是有限机制发现，须逐项比较上述近邻贡献；单个显著差异不足以形成新理论或顶会论文。若匹配失败、增量不能独立确认或已有工作覆盖，应停止新算法并整理边界/负面成果。当前不预判实验正负，不因为原始H显著而降低I门槛。

## 官方实现读取范围

Knockout已具体核查Mamba2 minimal_mamba2.py的跨Token/特征mask接口和Mamba1 knockout_scan/ssm_interfere；ROMBA核查src/hooking/mamba.py的Conv、SiLU、SSM及down-projection hook；Migration核查audit/mamba2_prune.py、mamba2_check.py、mamba2_mechanism.py的冻结局部选择性参数及机制审计。最初下载还包含非Mamba模型的通用文件，它们不作为Mamba技术结论依据；补充Mamba特定文件已单独锁SHA。GHOST/Replay快照与H版本一致，无新增复现声明。
