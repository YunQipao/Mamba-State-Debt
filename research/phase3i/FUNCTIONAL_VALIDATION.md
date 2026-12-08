# 功能与真实生成边界

这些是冻结的次要结构化任务，不是重新匹配任务质量后的独立机制确认，不能救回主检验。主检验失败后停止384-input记忆Confirmation；保留未执行bank和seal。仅完成已经启动的48-input/4族Discovery记忆pilot，以及独立96-input/16族生成边界。

## 固定Token记忆pilot

三种关系、prefix或gap写入、两种标签交换。Full未过滤能力：颜色8/16、数字11/16、shipping4/16。**四事实shipping低于冻结.40门槛，BLOCKED**，没有换模板或删除难样本。颜色/数字只有4族，以下只作描述。

所有48个Native分段no-op、144个同局部轨迹和144个FP64 Dormant衰减门禁通过，无数值拒绝。查询during使用实际Reduced路径，after才恢复Full；二者不能混为同一历史效应。

以Head18为例，恢复后数字prefix事实准确率：Zero0/8、Decay Dormant5/8、Local5/8、Full Gap5/8；gap事实分别2/8、2/8、6/8、6/8。它符合已知分解：Decay可保住prefix互补值，却不补gap互补写入。这不是新的储存/传递/读出分工定律。颜色prefix Full也仅3/8，不对该cell宣称普遍功能保持。

SSM逐层记录prefix互补、缺失写入、跨层误差及有符号交叉项。完整Local所需的实际各层输入轨迹、干净checkpoint和Full局部更新全部标记为Oracle；Head缺失dt/投影等不能凭空获得。Dormant采用实际分配的Full形状额外诊断buffer，不把非零元素数当真实存储。当前逻辑Head与BASS均保留完整Conv历史；不是删除inactive Conv的物理模型。

每条记录都保留active cache、Full查询cache、checkpoint、layer-input日志、Token日志及实际子过程诊断时间。不同strategy的通用info字段表示本次诊断保留的信息，**不能把所有字段当每种部署方案的必需成本**：Zero不需要checkpoint/trace，Dormant另需互补状态，Local需checkpoint+trace+Full局部计算，Full Gap需checkpoint+Token日志+整模型重算。所有层Full输入/Oracle参考副本、Q和工作区仍在诊断进程中；本轮不据其峰值或子过程时间宣称服务加速。

## 有限自由生成

预先冻结为两事实、四Token第一答案、恢复后四Token第二答案，未根据pilot的shipping表现替换任务。16族×3关系×2交换=96输入，3路径×4策略=1152记录。96个Native no-op、288个局部一致性和288个**实际生成历史**Native重算门禁全部通过。Full在这个较简单、独立冻结的两事实bank第一答案准确率为颜色27/32、数字30/32、shipping18/32，均超过.40。

|路径/关系|第一答案正确|Zero的第二答案|Local的第二答案|实际历史Full Gap的第二答案|始终Full自身历史第二答案|
|---|---:|---:|---:|---:|---:|
|Head18/颜色|3/32|4/32|26/32|26/32|28/32|
|Head18/数字|0/32|0/32|32/32|7/32|28/32|
|Head18/shipping|0/32|0/32|6/32|11/32|28/32|
|BASS96/颜色|24/32|26/32|28/32|29/32|28/32|
|BASS96/数字|30/32|30/32|28/32|29/32|28/32|
|BASS96/shipping|19/32|22/32|26/32|28/32|28/32|

每项32条来自16族×两交换，统计单位仍为族，不把策略行当独立样本。报告按预定义标签类别、大小写和标点解析，不以逐Token字符串一致率衡量质量；这是有限答案类别任务，不是通用语义评价，对别名/自由释义的覆盖有限。

Zero、Local和Full Gap沿**同一条实际缩减路径所生成的第一答案历史**恢复；始终Full沿它自己的生成历史，因此两者不是相同Token反事实。Head18与state-only18-D0的第一答案相同，后者的完整逐族结果也保留。Head数字Local第二答案32/32而精确Full Gap只有7/32是必须保留的反例，不能因其不符合“精确恢复最好”而删除或解释成新恢复算法。Full Gap经Native一致性门禁后，只能保证回到实际错误历史对应的Full状态，不保证回到Full自己本会生成的历史，更不保证每项任务指标单调改善。

Head颜色完整Gap的联合两问成功仅2/32，始终Full为26/32；即使第二问显著恢复，第一问的已输出错误仍在。BASS96整体更接近Full，但这些任务中没有同时匹配gap质量，不能支持主张的纯独立路径效应。

证据：memory-pilot-v1与选定memory-pilot-analysis-v2.json；generation-v1与generation-analysis-v1.json。全部族、logit对比、答案NLL、准确率和区间都保留，负面/不符合直觉的结果未删。旧方向任务数值失败没有重试或放宽；BF16与完整跨块梯度仍为继承BLOCKED。

**判定：** 已知prefix/gap损失及“事后状态正确≠修复已输出错误”的边界得到有限描述；没有新的跨任务独立机制确认。四事实新关系能力BLOCKED，完整功能确认按主停止条件不推进。
