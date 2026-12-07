# Prefix丢失与gap漏写的功能影响

数据来自已封存H原始记录；聚合SHA256 `46ff9b49daafe7807caf4dabf2eda8c7cfa6c693d884ffc5c10f12b2babb5ca3`。门禁失败保留，未运行不填零。

固定Q下，每层在实际局部输入轨迹上：`H_L = (H_prefix * decay) + gap_writes`。互补子空间分量分成旧信息P与新写入G；Zero缺P和G，Decay Dormant保留P而缺G，Local恢复二者。Freeze保留未衰减P，不等于Decay。不同state坐标同一Head共享标量衰减，不能假设天然各有遗忘率。

|任务/目标写入位置|完整族/64|门禁状态|
|---|---:|---|
|color/prefix|59/64|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|color/gap|60/64|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|color/both|64/64|PASS|
|digit/prefix|49/64|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|digit/gap|54/64|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|digit/both|64/64|PASS|
|direction/prefix|0/64|BLOCKED_PILOT|
|direction/gap|46/64|BLOCKED|
|direction/both|58/64|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|

|任务/位置|主对比|准确率差pp及校正区间|状态|
|---|---|---|---|
|color/prefix|prefix_drop|-22.88136 [-36.44068, -11.01695], n=59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|color/prefix|gap_writes|-1.69492 [-5.93220, 0.00000], n=59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|color/gap|prefix_drop|1.66667 [-3.33333, 7.50000], n=60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|color/gap|gap_writes|-26.66667 [-39.16667, -15.00000], n=60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|color/both|prefix_drop|-14.06250 [-23.43750, -5.46875], n=64|PASS|
|color/both|gap_writes|-15.62500 [-25.78125, -7.03125], n=64|PASS|
|digit/prefix|prefix_drop|-23.46939 [-36.73469, -11.22449], n=49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|digit/prefix|gap_writes|0.00000 [-5.10204, 5.10204], n=49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|digit/gap|prefix_drop|0.00000 [-4.62963, 4.62963], n=54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|digit/gap|gap_writes|-18.51852 [-31.48148, -6.48148], n=54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|digit/both|prefix_drop|-17.18750 [-27.34375, -7.81250], n=64|PASS|
|digit/both|gap_writes|-7.03125 [-14.84375, -0.78125], n=64|PASS|
|direction/prefix|prefix_drop|NOT_RUN|BLOCKED_PILOT|
|direction/prefix|gap_writes|NOT_RUN|BLOCKED_PILOT|
|direction/gap|prefix_drop|0.00000 [-6.52174, 6.52174], n=46|BLOCKED|
|direction/gap|gap_writes|-29.34783 [-45.65217, -13.04348], n=46|BLOCKED|
|direction/both|prefix_drop|-22.41379 [-36.20690, -10.34483], n=58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|
|direction/both|gap_writes|-12.06897 [-21.64871, -3.44828], n=58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|

`prefix_drop`为Zero−Decay，`gap_writes`为Decay−Local，均在恢复Full后的查询评价；18个预留名额不因阻塞而回收。区间以同一族两个标签交换版本为单位，不将策略记录当独立样本。方向prefix在pilot即BLOCKED，其他单元仍须确认自己的完整性；门禁筛选后的结果有选择偏差，不外推全部请求。

|任务/位置|策略（查询恢复后）|正确/Full正确/条数|答案ΔNLL|正确−反事实logit差变化|
|---|---|---|---|---|
|color/prefix|decay_dormant|83/87/118|0.03009 [0.01853, 0.04250], n=59|-0.04598 [-0.06774, -0.02489], n=59|
|color/prefix|full_gap_recompute|87/87/118|0.00000 [-0.00000, 0.00000], n=59|0.00000 [-0.00001, 0.00001], n=59|
|color/prefix|local_exact|85/87/118|0.01197 [0.00472, 0.02014], n=59|-0.01316 [-0.02639, -0.00070], n=59|
|color/prefix|zero_natural|56/87/118|0.49156 [0.43173, 0.55040], n=59|-0.73719 [-0.88238, -0.59711], n=59|
|color/gap|decay_dormant|70/93/120|0.39215 [0.33047, 0.44891], n=60|-0.71534 [-0.88072, -0.55403], n=60|
|color/gap|full_gap_recompute|93/93/120|-0.00000 [-0.00001, 0.00000], n=60|0.00000 [-0.00000, 0.00001], n=60|
|color/gap|local_exact|102/93/120|-0.06389 [-0.08915, -0.03902], n=60|0.07101 [0.02119, 0.12051], n=60|
|color/gap|zero_natural|72/93/120|0.41838 [0.35017, 0.47746], n=60|-0.73983 [-0.91043, -0.57149], n=60|
|color/both|decay_dormant|88/110/128|0.16764 [0.12921, 0.20501], n=64|-0.35013 [-0.43335, -0.28132], n=64|
|color/both|full_gap_recompute|110/110/128|0.00000 [-0.00000, 0.00000], n=64|-0.00000 [-0.00001, 0.00001], n=64|
|color/both|local_exact|108/110/128|0.04474 [0.01689, 0.06955], n=64|-0.12608 [-0.20313, -0.04852], n=64|
|color/both|zero_natural|70/110/128|0.46728 [0.39762, 0.53461], n=64|-1.01012 [-1.16732, -0.86285], n=64|
|digit/prefix|decay_dormant|84/87/98|0.03432 [0.01864, 0.05108], n=49|-0.06664 [-0.09954, -0.03479], n=49|
|digit/prefix|full_gap_recompute|87/87/98|0.00000 [-0.00001, 0.00001], n=49|-0.00001 [-0.00003, 0.00001], n=49|
|digit/prefix|local_exact|84/87/98|0.02077 [0.00928, 0.03415], n=49|-0.03035 [-0.06389, -0.00401], n=49|
|digit/prefix|zero_natural|61/87/98|0.47365 [0.39177, 0.55217], n=49|-0.75805 [-0.93182, -0.57575], n=49|
|digit/gap|decay_dormant|80/98/108|0.39547 [0.33464, 0.46255], n=54|-0.73702 [-0.88854, -0.58632], n=54|
|digit/gap|full_gap_recompute|98/98/108|0.00000 [-0.00001, 0.00001], n=54|-0.00000 [-0.00002, 0.00002], n=54|
|digit/gap|local_exact|100/98/108|-0.03813 [-0.05972, -0.01716], n=54|0.06457 [0.01122, 0.11570], n=54|
|digit/gap|zero_natural|80/98/108|0.41211 [0.35165, 0.47787], n=54|-0.75316 [-0.89904, -0.60116], n=54|
|digit/both|decay_dormant|112/118/128|0.11729 [0.08970, 0.14640], n=64|-0.40201 [-0.49616, -0.31602], n=64|
|digit/both|full_gap_recompute|118/118/128|0.00000 [-0.00000, 0.00001], n=64|-0.00001 [-0.00003, 0.00001], n=64|
|digit/both|local_exact|121/118/128|0.03045 [0.00478, 0.05837], n=64|-0.18393 [-0.28783, -0.07769], n=64|
|digit/both|zero_natural|90/118/128|0.40751 [0.33292, 0.49009], n=64|-1.07021 [-1.22170, -0.90525], n=64|
|direction/gap|decay_dormant|39/66/92|0.27481 [0.21753, 0.33298], n=46|-0.48109 [-0.61054, -0.36602], n=46|
|direction/gap|full_gap_recompute|66/66/92|0.00000 [-0.00000, 0.00001], n=46|0.00000 [-0.00001, 0.00001], n=46|
|direction/gap|local_exact|66/66/92|-0.02201 [-0.04601, 0.00410], n=46|0.03835 [0.00771, 0.06805], n=46|
|direction/gap|zero_natural|39/66/92|0.27614 [0.20975, 0.33591], n=46|-0.49825 [-0.63088, -0.37650], n=46|
|direction/both|decay_dormant|80/94/116|0.12395 [0.09498, 0.15136], n=58|-0.22923 [-0.29404, -0.16824], n=58|
|direction/both|full_gap_recompute|94/94/116|0.00000 [-0.00000, 0.00001], n=58|-0.00000 [-0.00001, 0.00001], n=58|
|direction/both|local_exact|94/94/116|0.01670 [-0.00438, 0.03723], n=58|-0.03390 [-0.07567, 0.01013], n=58|
|direction/both|zero_natural|54/94/116|0.37011 [0.31196, 0.42787], n=58|-0.69632 [-0.85925, -0.55684], n=58|

查询期间保持低维的结果、Freeze、有限32-token零初态重放及gap-writes-only Oracle在原始记录。后者从Local减去prefix分量，是离线Oracle，不能部署；Local要求干净checkpoint与实际层输入日志。完整gap重算使用原Token与Full checkpoint；局部精确不能自动等同全反事实轨迹，Full也未必给出每道记忆题最好的答案。Zero的全部损失不得归于gap。

次要2事实/32干扰与8事实/128干扰只用同一批前16族，原始来源已在确认前冻结；不是新增独立族或主门槛替换，能力/数值不合格的条件不作scaling law或普遍长期记忆结论。

## 功能分离的实际证据与边界

只在prefix出现目标事实时，Zero−Decay准确率差：颜色−22.88pp（校正区间[−36.44,−11.02]，59族），数字−23.47pp（[−36.73,−11.22]，49族）；此时Decay−Local没有稳定的大损失。只在gap出现事实时，Decay−Local为颜色−26.67pp（[−39.17,−15.00]，60族）、数字−18.52pp（[−31.48,−6.48]，54族）；Zero−Decay接近零但并非正式等效检验。这区分了丢掉既有分量与漏写新分量，不再把Zero全部损失解释为gap漏写。

两个区间都出现目标事实时，颜色/数字64族均完整，两个分量仍有影响；重复事实并未自动完全补偿。方向prefix在pilot阻塞，方向gap确认只有46/64完整族，低于75%而BLOCKED，不能因为该单元的区间显著就领取确认支持。方向both为58/64，只能在数值接受条件下解释。原始拒绝样本和18个名额完整保留。

位置之间的实际序列长度与重复次数不同，不能直接把跨位置差异当作纯时间位置因果效应。上述主要识别来自每个位置内部同一实际Token轨迹的策略配对。另外，gap写入的层输入可能重新携带prefix事实，故“prefix-only”指事实文本只在前段出现，不等于所有层gap输入都不含旧信息。结论限于这些关系模板、事实数量、长度和FP32门禁接受范围。

图figures/prefix_gap.png将BLOCKED单元留空，方向both及部分颜色/数字格只代表数值接受条件下的样本。全部拒绝数与策略表保留；次要数量/干扰条件及小样本Oracle详见SUPPLEMENTARY_DIAGNOSTICS.md，不作独立确认或新的scaling结论。

成本勘误：原始通用row对partial32和gap-writes-only Oracle的辅助字段写0，并不代表不需要历史信息。partial32实际需要每层最近35 Token输入（32重放＋3 Conv warmup），130M共2.46094MiB最低环形信息量；当前诊断实际持有全gap trace，并非已实现低驻留环形原型。gap-only Oracle还依赖完整Local状态与prefix互补分量，不能当零成本方案。完整字段/派生成本见private history-costs-v2.json，原预测/记录不改。
