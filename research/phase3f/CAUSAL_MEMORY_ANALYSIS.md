# 储存、传递与读出：受控但有限的因果诊断

全部Clean/Corrupted交换事实、固定强度1。Full反事实donor只作离线Oracle，不进入可部署排序。SSM、Conv、post-norm Head输出、残差对象严格区分。SSM2Heads替换16384值，Head输出替换128值；不将不同对象的绝对效应直接当同预算排名。

## 数值门禁与失败

causal-v1保留11个完整有效配对后的失败；数字family11在block/no-op对Native完整路径relativeL2约3.53e-5，超过原2e-5。精确输入追加探针显示Native prefix+step也有超阈值条件，不能单独断言block实现错。原始失败和全部layer/cache误差均保留，未改阈值、未用历史重算冒充Native验收。

causal-v2继承已完成有效记录并只处理未完成输入；先检验两个边界no-op/clean全状态正例，再做干预。实际有效配对：{'color': 8, 'digit': 5}，拒绝数3。区间是条件于通过数值门禁的探索区间，不是完整随机样本的正式因果确认。

## 查询前状态与查询读出

|任务|层|组|干预对象/位置|目标概率提升描述性区间|
|---|---:|---|---|---|
|color|0|language-high|postnorm-head/query|0.0000 [-0.0000, 0.0000]|
|color|0|query-high|postnorm-head/query|-0.0000 [-0.0000, 0.0000]|
|color|12|language-high|postnorm-head/query|-0.0001 [-0.0003, 0.0002]|
|color|12|query-high|postnorm-head/query|0.0021 [0.0005, 0.0048]|
|color|23|language-high|postnorm-head/query|0.0029 [0.0012, 0.0048]|
|color|23|query-high|postnorm-head/query|-0.0006 [-0.0024, 0.0011]|
|color|0|language-high|ssm/prequery|-0.0000 [-0.0000, 0.0000]|
|color|0|query-high|ssm/prequery|0.0000 [-0.0000, 0.0000]|
|color|12|language-high|ssm/prequery|0.0000 [-0.0000, 0.0000]|
|color|12|query-high|ssm/prequery|0.0000 [-0.0000, 0.0000]|
|color|23|language-high|ssm/prequery|-0.0000 [-0.0000, 0.0000]|
|color|23|query-high|ssm/prequery|-0.0000 [-0.0000, 0.0000]|
|digit|0|language-high|postnorm-head/query|-0.0000 [-0.0000, 0.0000]|
|digit|0|query-high|postnorm-head/query|0.0000 [0.0000, 0.0000]|
|digit|12|language-high|postnorm-head/query|0.0004 [-0.0001, 0.0012]|
|digit|12|query-high|postnorm-head/query|0.0016 [0.0002, 0.0035]|
|digit|23|language-high|postnorm-head/query|0.0007 [0.0002, 0.0013]|
|digit|23|query-high|postnorm-head/query|-0.0034 [-0.0060, -0.0008]|
|digit|0|language-high|ssm/prequery|0.0000 [0.0000, 0.0000]|
|digit|0|query-high|ssm/prequery|0.0000 [0.0000, 0.0000]|
|digit|12|language-high|ssm/prequery|0.0000 [0.0000, 0.0000]|
|digit|12|query-high|ssm/prequery|-0.0000 [-0.0000, 0.0000]|
|digit|23|language-high|ssm/prequery|0.0000 [-0.0000, 0.0000]|
|digit|23|query-high|ssm/prequery|0.0000 [0.0000, 0.0000]|

所有facts-end、Conv、联合、其他族状态、无效时刻、残差较大预算Oracle保留原始数据。不将“本层状态作用低”解释为“该Head无历史作用”：它可能此前已经把事实传到下游状态。完整恢复正例不等于可部署恢复算法。严格E有限删除反转0/2仍保留，不能用换成patching后分数不同声称通过原假设。

## 训练后的状态依赖

仅4探索族/任务，同一原始坐标交集中的2Heads，比较Gradient/Joint在混合训练前后。局部索引明确映射至原Head，不因裁剪后索引重新命名。probability gain受基线能力/饱和度影响，变化本身不证明训练将信息因果迁移到另一条路径。

原训练后probe检查了clean正例但缺corrupt no-op，因此追加独立companion gate：同32配对的clean/corrupt各一路，对比Native whole与prefix-step末查询logits及全部cache。两条均通过才进入下表，原效应记录不重跑、不删改；补验结果：{'status': 'DIAGNOSTIC_COMPLETE', 'checks': 64, 'passed': 62, 'scope': 'Reject original trained-storage family unless BOTH trajectories pass; all original effect records remain immutable. No threshold relaxation.', 'rejected_pairs': [['joint', 'color', 'phase3f/discovery/family0'], ['train-C-gradient-memory', 'digit', 'phase3f/discovery/family0']]}

|模型|任务|层|有效族|SSM donor替换概率提升区间|
|---|---|---:|---:|---|
|gradient|color|0|4|-0.0000 [-0.0000, 0.0000]|
|gradient|color|12|4|-0.0000 [-0.0000, -0.0000]|
|gradient|color|23|4|-0.0000 [-0.0000, 0.0000]|
|gradient|digit|0|4|0.0000 [-0.0000, 0.0000]|
|gradient|digit|12|4|-0.0000 [-0.0000, -0.0000]|
|gradient|digit|23|4|0.0000 [-0.0000, 0.0000]|
|joint|color|0|3|-0.0000 [-0.0000, 0.0000]|
|joint|color|12|3|-0.0000 [-0.0001, -0.0000]|
|joint|color|23|3|-0.0000 [-0.0000, 0.0000]|
|joint|digit|0|4|0.0000 [-0.0000, 0.0000]|
|joint|digit|12|4|-0.0000 [-0.0000, 0.0000]|
|joint|digit|23|4|0.0000 [-0.0000, 0.0000]|
|train-C-gradient-memory|color|0|4|-0.0000 [-0.0000, 0.0000]|
|train-C-gradient-memory|color|12|4|0.0000 [-0.0000, 0.0000]|
|train-C-gradient-memory|color|23|4|-0.0000 [-0.0000, -0.0000]|
|train-C-gradient-memory|digit|0|3|-0.0000 [-0.0000, 0.0000]|
|train-C-gradient-memory|digit|12|3|-0.0000 [-0.0001, 0.0000]|
|train-C-gradient-memory|digit|23|3|-0.0000 [-0.0000, 0.0000]|
|train-D-joint-memory|color|0|4|0.0000 [-0.0000, 0.0000]|
|train-D-joint-memory|color|12|4|-0.0000 [-0.0000, 0.0000]|
|train-D-joint-memory|color|23|4|0.0000 [-0.0000, 0.0000]|
|train-D-joint-memory|digit|0|4|-0.0000 [-0.0000, 0.0000]|
|train-D-joint-memory|digit|12|4|-0.0000 [-0.0000, -0.0000]|
|train-D-joint-memory|digit|23|4|-0.0000 [-0.0000, 0.0000]|

target-write-v1额外在真正目标答案value Token与facts前无效Token作同2Heads读出替换，并提供同实现范数的随机方向。不同模型若被数值门禁拒绝不同族，则表格不是完全配对训练前后效应，不能以均值差证明路径迁移。它不同于all-facts-end位置，不能混称实际写入gate。原始目标位置由序列中唯一目标label解析，不猜测旧offset。

三种干预定义可清楚区分，尚未得到跨任务、跨模型稳定的储存/传递/读出因果分工。选定2Heads的SSM donor影响多数很小，不能证明它们没有储存事实：冗余/分布式编码、时间窗口与干预覆盖不足都是未排除解释。查询Head输出替换和残差Oracle并非相同对象/预算，不能凭二者差值证明角色反转。继承E的严格反转0/2失败仍不被本探索覆盖。

创新风险：COLM2024 Romba、Residual Streams Read/Recurrent States Remember、Input-driven state audit已覆盖因果追踪及不同carrier功能。当前小样本/数值拒绝的证据不足以宣称新普遍机制，因此不扩370M或正式因果确认。
