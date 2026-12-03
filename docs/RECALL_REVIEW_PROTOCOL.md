# 独立记忆召回协议

## 任务与比较边界

自建自然语言、单查询、四标签键值检索，参考[Zoology的关联召回任务](https://github.com/HazyResearch/zoology)。Zoology/MQAR训练合成模型的原协议与本项目零样本预训练语言模型不同；这里不声称官方MQAR网络、训练或论文数字复现。

每个独立样本族包含随机人物全名/物品实体、随机颜色事实、位置/neutral filler。四种句法模板、十二类neutral句只规定任务格式；事实实体及分配、布局按独立RNG抽取，不能把旧四个静态提示的副本当大样本。共享词或模板本身不构成已排除预训练污染的证明。

每族两个反事实变体只交换目标与另一个事实的颜色，恰好两个token变化，query相同。四个候选颜色均为一个NeoX token；标签不作为未来答案附加进输入，模型只读完整prompt并预测下一token。主指标为四标签argmax，另报全词表不受限argmax和answer NLL；四标签KL明确不是full-vocabulary KL。

不相关query负对照保留相同context，询问未出现在事实中的另一实体；它不具有相应答案。四事实猜测率25%，两事实可见值猜测率50%；recency heuristic及wrong-label对照另报。统计单位始终为样本族，两个变体、七个策略、两种模型不是更多独立样本。

## 冻结与隔离

- Calibration：32族/64变体，保留不用来训练或评分排序。Gradient仍使用旧WikiText train8，不读此处Test。
- Validation：512族/1024变体，候选四/二事实×128/256 context tokens。两个模型Full能力及Full−null配对CI按预注册规则选择；偏好四事实，不为获得更高Test成绩回退。
- Test：仅在上述选择冻结后生成，1024独立族、2048变体；选中的四事实128/256各512族。context长度不含末尾query；具体总输入长度和从事实起点到query距离保存在行数据。

跨split实体（含null实体）、族和完整token序列交叠0。独立于生成器的文本解析器从decoded context提取事实、解析query，检查真实答案和null无对应事实，并通过错误metadata负例。模板和基础词可能在预训练中出现，不能宣称全生命周期零污染。

只看Validation的选择已固定：130M四事实128/256为56.25%/51.56%，370M为65.63%/63.28%，全部通过对猜测与null的预设能力门槛。Test不能用于改任务、mask、阈值或剔除异常。

## 固定宽度矩阵与指标

Mamba2-130M/370M、FP32、batch1，Full、Static Prefix、Random seeds0/1/2、Gradient、Anchor。所有序列从空状态独立执行，全程固定width；没有Full→Narrow→Full、状态冻结/恢复或新State Debt方法。130M窄预算528/576，370M1440/1536，Anchor整数总head预算相同。新校准与原mask一致，并绑定源run及seal。两尺度继承每层去2头，保留比例分别91.67%/93.75%；这是两尺度覆盖，不是固定相同比例的严格规模泛化实验，不将差异仅归因模型大小。

预定质量记录2×7×2048=28,672，独立族仍1024/策略/模型。Full额外运行相同规模null控制，所以不能把各策略质量总wall直接当推理速度比较。每条记录包含四logits/logprobs、target/global logsumexp、全词表prediction token、预算、输入指纹，使独立auditor能重算accuracy、NLL、KL及配对CI。

主表按长度分别计算2,000次family bootstrap和与Full配对差值；长度等权总体表为次要汇总，bootstrap在长度内重采样。Random各seed保留，seed不是独立训练重复。最终若Test能力失败，保留原结果并重新设计另一个独立版本，绝不从旧Test挑选通过单元。

新方法或第三阶段调参不得使用本轮Test作超参数选择；后续核心假设正式验证需另行预注册数据/日程并遵守Calibration/Validation/Test边界。本轮没有生成或执行新方法实验。
