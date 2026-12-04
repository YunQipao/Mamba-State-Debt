# 查看独立test之前的补充冻结

延续TRAINING_PROTOCOL，不改原门槛，不调低数值容限。

50%三方法完成后按validation判断：如均不满足ΔNLL≤0.1，依序追加67%、83% KD，仍为rank8、262144预测token、同序列/种子和优化器。不是按test挑宽度。Full LoRA LM保留为同语料适配控制。完整矩阵中的所有成功训练与负面结果均进入报告；不只报告最优方法。

独立质量评价固定使用data-v1/test32篇，每篇最多512个预测token。方法为原Full、三宽度未训练物理模型、所有上述已完成checkpoint、Full LM控制。选择checkpoint仍仅用validation。训练方法主要对原Full报告配对ΔNLL、对同宽未训练模型报告恢复率；同时列Full LM，避免把普通领域适配全归因于剪枝恢复。五个窄训练比较和下述一个可能延长比较，采用Bonferroni同时区间α=.05/6，文档为bootstrap单位，seed847225，20000次。若某训练失败或延长未触发，校正数仍保持六个，不事后缩小。新recall32族×2变体、LAMBADA32题是预先固定次要任务，族/题为单位。greedy生成目标长度与teacher-forced分开。

D1可用性按验证集和独立test区间共同判断；仅均值到0.1但区间较宽，不直接批准D2。若无宽度达到可用性，D2/D3复杂训练停止，本轮结论限小token预算，不宣称更大训练也不可能成功。若曲线仍有清晰下降，可另行先冻结≤100万token的单一延长实验，不能看test后选学习率或新损失。

固定延长规则（尚未读取新test）：若83%短KD的validation ΔNLL>0.1，且最后64步验证NLL下降≥0.002，则仅83% KD重置到相同原始初始化，使用相同rank/LR/损失/数据顺序，预算976步=999424预测token，余弦学习率按新总步数定义。这是新的较长预算试验，不冒充原256步checkpoint续跑，不与其他25万token方法作同预算优越性宣称。否则不延长。无进一步宽度/LR/rank搜索。约100万token仍不满足可用性则停止D2/D3。本轮不以数据集上的改善外推大规模训练。

性能仅在合并LoRA和对应缓存门禁通过后运行，FP32，batch1/16，prefix128+decode128，9次热重复，另列冷prefill和图捕获。Native和Packed两引擎均用Eager/Graph；主参照取同batch下最快的Full。每个质量点绑定同宽度、同checkpoint，不与其他宽度速度拼接。固定静态部署并不等同可逆动态弹性；完整权重、预打包副本与checkpoint常驻的额外成本另列。首轮无量化Full与同参数独立小模型实测，不作最终部署胜出声明。

为控制测量成本，稳态Decode单独计32步，完整请求仍实测128-token Prefill+128-token Decode。每宽度只选择validation NLL最低的已训练checkpoint做性能，所有方法仍作质量评价，未测速的checkpoint不借用其他checkpoint时间。原Full和同预算Full LM控制均保留。相同模型/引擎形状全按统一9次重复；重复区间只表示本次GPU会话的时序噪声，不表示跨机器泛化。

MatMamba新宽度接口补充scan/step、cache与错误state索引/丢Conv负对照；BF16追加旧输入逐层定位，仅诊断，不用于主性能。全部新增任务必须串行等待当前训练队列结束，避免GPU重叠。
