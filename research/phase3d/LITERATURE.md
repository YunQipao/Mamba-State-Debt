# 质量补偿与兼容性：原文和代码核查

核查日期2026-12-04，范围2024–2026，LLM-Pruner 2023因直接相关保留。继承Phase3C文献来源与六份作者源码锁定，不把本轮机制适配当原论文完整复现。

|工作|已经覆盖的机制|本轮可比较范围与新颖性限制|
|---|---|---|
|[LLM-Pruner，NeurIPS2023](https://arxiv.org/abs/2305.11627v3)|结构剪枝后LoRA恢复|普通剪枝+LoRA是既有方法。本轮只用同token语言建模，不冒充其指令数据/Transformer整篇复现。作者[post_training.py](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py)已核查。|
|[MatMamba，2024预印本](https://arxiv.org/abs/2410.06718)|联合训练嵌套内部宽度、可提取多规模子模型|官方权重而非新训练。当前源文件把head_dim设为d_model/32，130M为24，full为64heads；纯Mamba2-130M则24heads×64。残差d_model保持，内部前缀特征/heads变化，不能直接套任意Gradient映射。|
|[Mamba-Shedder，NAACL2025](https://arxiv.org/abs/2501.17088)|多结构物理压缩、可选训练恢复|静态物理缩宽和一般恢复都已有先例。新问题必须落实到同请求内资源变化、状态与质量，而非声称物理裁剪首创。|
|[SSM PEFT/SDT，ICML2025](https://proceedings.mlr.press/v267/galim25a.html)|线性LoRA和SSM维度选择性调优；附录E.2专门讨论Mamba2|Mamba2的A受约束，原S4逐状态维度选择不能直接搬用。本文实现LoRA加A_log/dt_bias/D/Conv参数族调优的明确机制基线，未实现原SDT warmup/重置/稀疏维度选择，不称SDT完整复现。作者[源码](https://github.com/furiosa-ai/ssm-peft/tree/6a0a7247cc8905d01c70089f620d46d565c259d2)已锁定。|
|[ElastiLM，MobiCom2025](https://github.com/yinwangsong/ElastiLM)|Anchor、排列一致结构、LoRA子模型、端侧模型/提示预算|原作者代码与Phase3C锁定一致。普通LoRA与端侧资源模拟并非新增贡献；必须有SSM递归前史不能被固定小模型替代的证据。|
|[Group-Aware SSM Pruning，NeurIPS2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b2438954d8c3cad59b3ef433b5c15072-Abstract-Conference.html)|保持SSM结构的group-aware剪枝+KD重训，hybrid 8B→4B|本轮Mamba2 groups=1，不能代表多组hybrid全配方。普通组约束蒸馏压缩已覆盖。|
|[Star Elastic](https://arxiv.org/html/2605.07182v1) / [Nemotron Elastic](https://arxiv.org/html/2511.16664v1)|多预算KD、分阶段资源控制、cache transplantation|训练、层结构和缓存坐标先核对，不能把冻结head停更的结果当其训练方法反例。具体审查见下。|
|[CHASE v2](https://arxiv.org/abs/2607.10110v2)|循环深度跳过后的cache-hole训练适配|随机切换训练和用训练适配缺失状态已经有直接竞争；纯head级、无checkpoint自然切换只构成问题设置区别，不能自动构成方法创新。未确认可运行官方权重/完整脚本，保持机制级参考。|
|[Quamba2，ICML2025](https://proceedings.mlr.press/v267/chiang25a.html)|多低位配置、Mamba2量化及实际部署|量化Full是资源强基线；当前FP32/BF16门禁不能代替官方低位kernel与质量复现。未安装该整栈时不能宣称最终资源Pareto优于它。|
|[ReplaySSM](https://arxiv.org/abs/2610.13778)|同轨迹状态输入缓存、延迟写回、回退及量化checkpoint|全token重算和训练兼容是不同代价；不能以本项目Python重放耗时替代其官方serving基线。|
|[State-offset Tuning，ACL2025](https://aclanthology.org/2025.acl-short.36/)|SSM状态侧PEFT|额外state偏置/适配本身已有先例，未来兼容约束需先胜过普通静态/随机切换训练。|

## Star Elastic Appendix D的关键边界

附录D使用的是Nano v2 Elastic 6B→12B缓存移植，并非本文纯Mamba2 head停更原型，也不是主文Nano v3 30B→12B全部实验的同一套权重。模型经过嵌套训练，保留对应层与坐标结构，测试KV、Conv和SSM移植及下游任务。该证据是任务级近似兼容，不能推导逐元素状态相等。[附录D](https://arxiv.org/html/2605.07182v1#A4)

主文支持head/channel等弹性轴，但“设计空间支持”不等于发布配置都裁掉这些轴。附录A明确Nano v3各预算保持32个attention heads、64个Mamba heads、相同层pattern，主要表列embedding及MoE FFN宽度。B.4.2注明最终模型不做depth reduction以利cache复用。这个结构区别不能遗漏。[原文附录A/B](https://arxiv.org/html/2605.07182v1)

附录D的Nano v2两尺寸完整head映射未在该附录逐项列出；必须继续核对对应训练配置，不能把v3固定64heads直接套到v2，也不能用通用12B-v2模型config假充Elastic 6B子模型配置。本轮没有下载这些大权重，不宣称完成其部署复现。已有论文直接覆盖“训练后移植可用”，本课题必须证明在明确的head停更/重启条件下仍有未被强训练基线消除的实际质量问题。

## 本轮实现与创新性判断

LoRA、CE/KL蒸馏、SSM参数族调优、静态多宽度、随机切换和一般资源模拟均视为既有机制基线。训练路径采用原生可微scan，无in-place inference cache反向；LoRA合并到物理投影后再测推理。额外参数族不同于原SDT的选择规则，训练参数预算和效果分别列，不以其名字扩大主张。

本轮LoRA in_proj包含共享B/C投影行，SSM参数族另外直接调A_log、dt_bias、D和Conv；未单独实施B/C状态维度稀疏筛选、SDT warmup/重置或原作者全流程。MatMamba作者仓库为[GenRobo/MatMamba](https://github.com/GenRobo/MatMamba)，使用既有锁定3233d4c7e7652ec13f203eb7b03f339c181660f6；本轮再次核对arXiv仍列2024-10-09 v1，SDT为2025-06-09 v3且ICML2025已接收。[MatMamba版本](https://arxiv.org/abs/2410.06718)，[SDT版本](https://arxiv.org/abs/2410.09016)。论文版本与实际执行源码/权重分别锁定，不能仅用最新网页标题代替运行来源。

潜在新增问题仅限：静态输出质量恢复后，未来输出是否仍依赖计算前史；可部署的训练/分配能否在保护Full能力、无完整checkpoint和无全gap重算下改善这个残余。若普通多宽度或随机切换训练已解决，停止新兼容损失。若D1无可用恢复，首先讨论压缩/训练预算边界，不强行推出动态算法。

代码审查发现SSM PEFT作者仓库主要含Mamba1扩展模块，不能因为论文含Mamba2表格就假定现有入口可直接作用于本项目Mamba2。当前不引入该仓库的旧PEFT依赖替换已验收环境。所有来源只作阅读和机制参考，无第三方整仓复制。
