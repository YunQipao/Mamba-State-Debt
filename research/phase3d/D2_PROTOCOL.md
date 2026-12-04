# D2既有机制pilot：独立test前冻结

仅D1验证集最优宽度达到原Full ΔNLL≤0.1时启动，仍需最终独立test共同评价可用性。这是对EVALUATION_PLAN执行顺序的前瞻补充：在任何新test预测前完成D2配置冻结与训练，不用D1 test结果选D2方案。若功能/梯度门禁失败则停止，不改数值门槛。

本轮只比较既有机制，不设计未来兼容损失。四方法：共享参数静态多宽度CE、共享静态多宽度CE+KD、随机切换CE、随机切换CE+KD。共用原始Full底座、Gradient原head坐标、rank8/alpha16、LR5e-4、warmup16/cosine、256步、batch4、262144预测token和相同训练样本；seed847229。共享LoRA同时作用于Full和所有子宽度，静态独立LoRA与它不同，分别报告。每种方法都更新完整LoRA参数，冻结底座及SSM参数。采用完整词表KL，CE/KL各0.5。

静态宽度按固定循环Full/67%/83%；切换按固定六种模式(1,67%,1)、(1,83%,1)、(67%,1,83%)、(83%,67%,1)、(1,83%,67%)、(67%,83%,1)，每段64/128/65输入Token。它们是固定随机化前的代表序列，不是自适应调度；所有策略同样预算。训练路径用官方可微SSD initial/final states与函数式Conv历史传递；inactive Conv及SSM均冻结，Shared B/C继续更新，无完整checkpoint或全gap重算。保留稠密状态，不能声称缓存容量减少。

每32步在相同16篇validation的257Token上按64 Full→64 83%→129 Full评价总NLL选择checkpoint；不得对各方法改选择目标。测试使用尚未查看的data-v1/test32篇、前513Token，固定prefix128，三种条件：83%/gap32、83%/gap192、75%/gap128。75%未训练，32/192 gap未作为训练中间段长度；所有条件都报告，不能只挑强效果。恢复后W8/W32、gap NLL、全序列NLL、Full能力及静态窄能力分列。

每个方法的前史效应相对其自身始终Full参考，避免把参数改变误称原模型H2。另相对原始Full教师报告绝对质量。状态差异可诊断，但不把State L2当唯一训练目标。Full→Narrow→Full只有Freeze基础机制，未进行F/L/A局部误差分解。功能门禁必须通过静态宽度Native对照、分块/整段、最终状态、错误状态负对照和真实LM-loss跨块梯度比较。

主要比较Switch-KD−Static-KD的W8前史ΔNLL，3个条件用文档级20000次bootstrap、Bonferroni α=.05/3；改善至少0.02才有实际意义，且gap相对原教师NLL不得恶化超过0.05，Full能力ΔNLL≤0.1。其余比较是次要证据。静态/切换总预算相同，但每个宽度经历的Token数不同，须保留日志。没有新兼容损失，不能从pilot成功自动得出新方法创新。先做130M，不因达到门槛自动开展完整论文实验或370M训练。
