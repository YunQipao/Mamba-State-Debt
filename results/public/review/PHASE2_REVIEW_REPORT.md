# 第二阶段复核与准入判定

判定：**READY**。仍停在第二阶段；不push，不执行H1–H5。范围仅限A100、Mamba2-130M/370M、FP32、batch1及当前已验收profile。

## 数值补丁复核

六个官方forward函数通过逐AST白名单核对，11处精度调整；helper、imports及顶层代码均核查。`dt*A`乘法仍FP32，累计/差分FP64，exp/state/readout原精度。反向源码未改，但重算调用绑定后的forward helper，因此中间量亦受补丁影响；其他backward读数仍可能cast FP32。不能宣传任意训练/packed/dtype路径正确。

独立FP64前向30条（补丁10/10）；生产模型默认kernel长缓存16/16。算子梯度12条，补丁4/4满足预先冻结200ppm梯度标准；错误prefix负例在梯度形状未被检出，原始False保留。另有5个完整真实mixer FP64 VJP通过，含130M历史层16，错误梯度索引负例全部拒绝；参数最大相对L2约6.9e-6。没有放宽旧forward误差阈值。

两模型在WikiText train8上新校准的完整排序及h-2/h-3 masks均与历史完全一致，因此不重复旧质量矩阵。新校准已绑定当前执行源码、实际库和输入。

|模型|长度|官方p50 ms|补丁p50 ms|比值|额外allocator bytes|
|---|---:|---:|---:|---:|---:|
|mamba2-130m|128|50.556|51.263|1.014|24,576|
|mamba2-130m|512|45.169|43.708|0.968|49,152|
|mamba2-370m|128|84.053|86.200|1.026|32,768|
|mamba2-370m|512|77.384|88.795|1.147|65,536|

测量进程仍有验收缓存/输出存活，绝对allocator峰值不代表孤立部署峰值；表中仅比较共同条件的差量。计时仅10次、固定顺序、无CUDA graphs，保留分布；小于1的比值不作为加速发现。补丁成本计入所用profile。前向861.79s和生产门禁391.35s的总墙钟包含首次JIT，不是纯GPU活跃计费。

## 来源记录复核

原始28份缺失HEAD/dirty绝不回填。历史29份只能归属到兼容源码，不证明原HEAD、所有脚本、执行环境或逐次权重加载；MatMamba旧LAMBADA逐行消费token hash也未记录。历史记录保留并降级说明。

新增prospective schema2逐次记录实际Git、全部关键src/tests/scripts/configs/docs、真实执行库版本、Torch/Triton入口及关键SSM源码、conv二进制、实际forward绑定、全部消费输入和模型/tokenizer SHA、真实命令/执行参数，以及结果seal。12项前置运行已独立核对。model-review-v1原环境profile误标保留，原始绑定证明其实际为fp64_cumsum；新记录从绑定派生实际profile，不能用环境字符串代替执行事实。

正式记忆评价使用原子样例journal；续跑只补缺失样例，要求相同Git/源码/输入与固定协议。actual resume选项与排除调度标志的protocol hash分别记录。所有中断日志保留；旧源标签错误和guard误判不伪装为数值通过。

## 独立大样本记忆基准

这是自建自然语言单查询键值检索，参考[Zoology](https://github.com/HazyResearch/zoology)关联召回任务范式，**不是官方MQAR网络/训练/原论文分数复现**。128/256 context tokens不含末尾query，四个候选答案词。主准确率为四标签分类，另报不受限next-token生成准确率；KL只对四标签归一化，answer NLL取完整词表。

校准32族/64变体（保留不用来训练），Validation512族/1024变体，Test1024族/2048变体。实体键、样本族、完整token跨split交叠0；独立文本解析所有事实与query并核对答案，错误metadata负例拒绝。变体仅交换两个答案token，每族是一个统计单位；策略/模型/变体不增加独立样本数。生成新事实不等于证明基础词/模板未在预训练出现。

只用Validation Full按预注册规则选择四事实128/256两条件，然后冻结Test。两事实候选的可见值猜测为50%，没有误用25%；最终未采用该fallback。Test不用于选难度、改mask或筛除样例。

主结果能力复核（固定两个长度，不按Test筛选）：

|模型|context tokens|Full准确率|family CI95|Null准确率|Full−Null配对CI95|完整词表答案NLL|
|---|---:|---:|---|---:|---|---:|
|130M|128|56.54%|[53.12, 60.06]%|24.02%|[29.20, 36.14]百分点|1.3444|
|130M|256|52.34%|[48.83, 55.76]%|25.78%|[23.04, 29.98]百分点|1.3414|
|370M|128|65.72%|[61.82, 69.34]%|25.78%|[35.74, 44.14]百分点|1.0218|
|370M|256|68.55%|[64.94, 72.17]%|25.29%|[39.16, 47.27]百分点|0.9103|

|模型|策略|总体四标签准确率|分层family CI95|不受限next-token|两变体均正确|
|---|---|---:|---|---:|---:|
|mamba2-130m|full|54.44%|[52.00, 56.74]%|54.44%|37.40%|
|mamba2-130m|static_prefix|39.06%|[37.06, 41.16]%|38.62%|15.23%|
|mamba2-130m|random-0|26.07%|[24.46, 27.69]%|17.38%|1.56%|
|mamba2-130m|random-1|41.89%|[39.60, 44.09]%|41.55%|19.53%|
|mamba2-130m|random-2|35.69%|[33.54, 37.94]%|32.32%|16.60%|
|mamba2-130m|gradient|37.21%|[34.81, 39.36]%|37.21%|18.26%|
|mamba2-130m|anchor|34.72%|[32.57, 36.91]%|34.47%|13.38%|
|mamba2-370m|full|67.14%|[64.65, 69.53]%|67.14%|58.59%|
|mamba2-370m|static_prefix|63.87%|[61.33, 66.26]%|49.56%|51.17%|
|mamba2-370m|random-0|57.52%|[55.03, 60.01]%|56.30%|42.09%|
|mamba2-370m|random-1|61.82%|[59.23, 64.26]%|60.11%|49.02%|
|mamba2-370m|random-2|55.22%|[52.73, 57.67]%|55.13%|38.48%|
|mamba2-370m|gradient|55.71%|[53.27, 58.16]%|55.71%|40.62%|
|mamba2-370m|anchor|43.90%|[41.65, 46.19]%|43.90%|23.54%|

Null仅保存逐条正确性标志，其聚合与配对CI由独立auditor重算；未保存完整Null预测向量，不能声称每条Null logit都可重新评分。主体预测完整保留四标签logits、目标logit与完整词表logsumexp，均独立重算。总体表为两个长度等权的次要汇总；主结果按长度分别保存。两模型继承每层去2头，保留比例91.67%/93.75%，不声称匹配相同比例的严格规模泛化。2,000次按族/长度分层bootstrap；各策略与Full按相同族配对。Random三个mask seed各自保留，不当独立训练seed。独立auditor重算logits→logprobs、accuracy、full-vocabulary NLL、四标签KL、配对CI、完整cohort和实际head总预算。两尺度共28,672条质量记录，独立族仍为1,024/策略/模型；Full null控制有额外模型调用。

正式召回v1/v2控制器所有已记录子进程尝试墙钟合计2444.89s；控制器记录的已结束资源等待间隔合计4179.92s，8次尝试中6次资源中断/启动失败，均保留。未完整计时的等待不补估算，阶段窗口上界覆盖全部；此为墙钟记账，不是GPU活跃计费。

130M最后成功尝试的策略最大PyTorch allocated峰值802,421,760 bytes；该范围含所执行的质量评价临时量，不是全阶段NVML峰值。

370M最后成功尝试的策略最大PyTorch allocated峰值1,811,009,536 bytes；该范围含所执行的质量评价临时量，不是全阶段NVML峰值。

## 必要条件与缺项

|条件|必要性|当前状态|
|---|---|---|
|N1: Native CUDA and production learned-model long-cache correctness|硬条件|PASS|
|N2: Verified backward and fresh gradient/anchor calibration; applicable because both methods are used|使用Gradient/Anchor时必要|PASS|
|N3: Independent 1024-family Test, both models capable, no Test-selected cells|硬条件|PASS|
|N4: Independent text oracle, no split/family/entity/token overlap, paired statistics and equal budgets|硬条件|PASS|
|N5: All completed prospective review and Test runs source/artifact/seal verified; historical limits remain|硬条件|PASS|
|N6: Measured patch cost, preserved failures/resource waits, below original 50 GPUh upper bound|硬条件|PASS|
|N7: Public safety, local/server source and raw-data sync, no push or Phase3|硬条件|PASS|

具体规则见`docs/PHASE3_ENTRY_CRITERIA.md`。CHASE官方训练、完整ReplaySSM serving、MatMamba从头训练、额外模型/机器以及低精度矩阵不是上述FP32限定范围的硬条件，仍按未完成披露。未修改官方scan的严格失败也不隐藏；只接受经过独立数学/CUDA/梯度/成本验证且明确命名的补丁profile。

旧28份来源缺陷不可追溯修复，仍限制旧证据；不是无限重复全部可信实验的理由。新阶段必须使用完整prospective记录，不把旧源码归属升级成原执行证明。

任务窗口GPU占用保守上界为6.913小时（包括CPU、JIT、等待和早期阶段），低于50h；不是实测GPU活跃计费。资源争用时只退出自己的GPU子进程、等待原GPU，不触碰其他任务。新memory质量wall含Full null额外调用，不能直接拿各策略总wall当decode速度比较。

最终交付需source/raw hash同步与公开安全审查。即使READY也只表示可交用户审核；未实现State Debt新方法，未执行H1–H5，未push。第三阶段建议仍先审核原H1与H2的固定日程、噪声基线和信息可用性边界。实际动态宽切换前还需整模型策略/缓存契约验收；当前适配器的固定宽度PASS不代表动态路径通过。H3新增训练路径及H4竞争性整模型恢复成本仍需对应验收，当前组件计时不能替代。以上仅列条件，没有执行。
