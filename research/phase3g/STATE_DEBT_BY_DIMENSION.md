# Dimension弹性与历史可恢复性

证据：`analysis.json` SHA256 `ee04bf91683fb2e4baadd466091669f65c21f9851d86ac8ae8cba981d26e6cd0`；原始版本、环境、权重及 seal 指纹见 `EVIDENCE_SUMMARY.json`。全部结果为真实执行，未运行不作零值。

|冻结主对比（W8）|效应与校正区间|接受文档|实质效应判定|
|---|---|---|---|
|bass96_missing_gap|0.00412 [-0.00793, 0.01580] (n=64)|64/64|未达到预定方向及0.02门槛|
|bass96_trajectory|-0.00184 [-0.01344, 0.00901] (n=64)|64/64|未达到预定方向及0.02门槛|
|coordinate96_trajectory|-0.00259 [-0.01355, 0.00730] (n=64)|64/64|未达到预定方向及0.02门槛|
|bass96_less_than_headjoint18|-0.39161 [-0.49831, -0.28459] (n=64)|64/64|SUPPORTED|

定义保持不变：F为相同Token一直Full；L为固定实际低维执行产生的逐层局部输入，从干净初态执行完整局部递归；A为实际降维/升维策略。Q在Conv/SiLU之后作用于B/C。Mamba2同一Head对全部State坐标共享标量衰减；固定Q下保留投影与局部递归一致，是已知代数性质，不是新理论。扩张补零不能从小状态恢复已丢弃分量。

Zero/Natural同时丢失缩减前的prefix分量，甚至drop-expand零gap也会损失信息；它不是纯粹缺少gap写入的实验。Decay Dormant保留并衰减prefix的互补系数，才能把缺少gap写入与历史初态损失分开，但活跃加休眠状态仍占完整容量。Head inactive衰减需额外完整dt投影，标为Oracle。Local精确重放用实际存在的层输入，不让恢复输出反向改写已记录历史；但输入日志与完整checkpoint均收费。

主要方向/效应按原锁判定，未显著不自动等效；区间在小范围也不声称做过未预注册的正式等效检验。W1/W32/W128、逐层Conv/SSM范数、方向余弦和交叉项均为次要结果，见曲线和原始state-errors。按向量关系 A−F=(A−L)+(L−F)，报告平方误差及2<u,v>，不相加范数。门禁拒绝不替换，超过25%的主cell标BLOCKED。比较Head与Dimension时缓存相近，但前者还改变即时D通路、投影和RMSNorm；观察到的差异不能全部归因于记忆容量。

恢复参考包括自然演化、prefix Freeze/Decay、有限32-token局部重放（零SSM初态，另有Conv预热）、完整局部重放、干净checkpoint+完整gap scan，以及从零状态重算prefix+gap。有限窗口不叫精确恢复；checkpoint+完整gap恢复固定Token历史的Full缓存/预测，不能修复此前已输出的Token。实际时间只属于带完整诊断的恢复子程序，不是部署端到端加速。新复杂恢复器仍缺乏超越这些基线的明确收益空间，NO-GO。

事实在低维阶段写入、查询在恢复完整维度后进行，gap实际长度包含事实而非固定128。数字动态任务探索Native分段no-op拒绝3/8（37.5%），按预设停止线BLOCKED；没有换样本或放宽容限。颜色/方向只在共同完整配对族上报告；方向仅89/128族，按独立族完整性不足75%标BLOCKED，其结果只是诊断，不作为确认支持；颜色111/128族仍是数值选择条件下的证据，预定18个准确率对比（Local−Full及Zero−Local）的区间另存planned_accuracy_contrasts；数字阻塞名额不回收。下表NLL等诊断保守按108个显示名额校正，不扩展为新的确认假设或数字动态结论。

|任务 / case / 策略|状态 / 接受完整族|正确 / Full正确 / 条数|Δ答案NLL区间|
|---|---|---|---|
|color / bass96-all / full_gap_recompute|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|155 / 155 / 222|-0.00000 [-0.00000, 0.00000] (n=111)|
|color / bass96-all / local_exact|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|164 / 155 / 222|-0.06094 [-0.08060, -0.04088] (n=111)|
|color / bass96-all / zero_natural|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|111 / 155 / 222|0.40784 [0.36709, 0.44724] (n=111)|
|direction / bass96-all / full_gap_recompute|BLOCKED / 89|109 / 109 / 178|-0.00000 [-0.00000, 0.00000] (n=89)|
|direction / bass96-all / local_exact|BLOCKED / 89|113 / 109 / 178|-0.02351 [-0.03616, -0.01098] (n=89)|
|direction / bass96-all / zero_natural|BLOCKED / 89|77 / 109 / 178|0.25927 [0.21464, 0.30832] (n=89)|
|color / coordinate96-all / full_gap_recompute|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|155 / 155 / 222|-0.00000 [-0.00000, 0.00000] (n=111)|
|color / coordinate96-all / local_exact|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|162 / 155 / 222|-0.06579 [-0.09412, -0.03917] (n=111)|
|color / coordinate96-all / zero_natural|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|108 / 155 / 222|0.43895 [0.39127, 0.48411] (n=111)|
|direction / coordinate96-all / full_gap_recompute|BLOCKED / 89|109 / 109 / 178|-0.00000 [-0.00000, 0.00000] (n=89)|
|direction / coordinate96-all / local_exact|BLOCKED / 89|119 / 109 / 178|-0.02733 [-0.04311, -0.01092] (n=89)|
|direction / coordinate96-all / zero_natural|BLOCKED / 89|81 / 109 / 178|0.25978 [0.21097, 0.31002] (n=89)|
|color / head-joint18 / full_gap_recompute|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|155 / 155 / 222|-0.00000 [-0.00000, 0.00000] (n=111)|
|color / head-joint18 / local_exact|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|196 / 155 / 222|0.08446 [-0.01032, 0.17786] (n=111)|
|color / head-joint18 / zero_natural|CONDITIONAL_ON_NUMERIC_ACCEPTANCE / 111|135 / 155 / 222|0.84133 [0.71970, 0.96290] (n=111)|
|direction / head-joint18 / full_gap_recompute|BLOCKED / 89|109 / 109 / 178|-0.00000 [-0.00000, 0.00000] (n=89)|
|direction / head-joint18 / local_exact|BLOCKED / 89|120 / 109 / 178|0.05574 [-0.02753, 0.13501] (n=89)|
|direction / head-joint18 / zero_natural|BLOCKED / 89|63 / 109 / 178|0.29492 [0.18198, 0.41232] (n=89)|

## 明确判定与新增混杂参照

在冻结的130M/rank96/gap128自然语料条件，missing-gap的W8效应0.00412，区间[-0.00793,0.01580]；BASS的L−F为−0.00184，区间[-0.01344,0.00901]；坐标96的L−F为−0.00259，区间[-0.01355,0.00730]。均未支持预定≥0.02的实质正向质量损失，区间上界也小于0.02；不把它表述为所有任务/秩/模型的无债务或正式等效结论。真实状态向量仍可不同。

实际BASS−Joint18的轨迹损失差−0.39161，区间[-0.49831,-0.28459]，支持这两种执行策略的差异，但不足以单独识别状态轴的因果贡献。新增四篇已查看Discovery文档的Head-state-only参照保留Full投影、D、Conv和RMSNorm，仅存/更新18个Head状态；9个CUDA比较单元全部通过。其Local−Full W8均值0.07038，普通Joint18同四篇为0.40684，BASS96为−0.00228。差异明显缩小，不能宣称全部0.39都来自状态维度本身，也不依据四篇数据估计因果贡献比例。该控制不加入正式确认矩阵，不能作为独立新发现。

颜色任务中Zero与Local的差异包含丢失prefix互补状态，不能仅称gap写入效应。Local164/222、Full155/222也表明Full反事实轨迹并非每项任务的最优轨迹；偏离Full不自动等于损害。方向89个完整族仅为BLOCKED诊断，数字动态确认未开展。

![Frozen dynamic effects](figures/dynamic_debt.png)

![Post-hoc instantaneous-path control](figures/head_axis_control.png)

![Memory after rank return](figures/memory_history.png)
