# State Dimension 强基线与独立功能确认

证据：`analysis.json` SHA256 `ee04bf91683fb2e4baadd466091669f65c21f9851d86ac8ae8cba981d26e6cd0`；原始版本、环境、权重及 seal 指纹见 `EVIDENCE_SUMMARY.json`。全部结果为真实执行，未运行不作零值。

采用130M、FP32，64篇新自然文档、三类各128个独立样本族；每族两个标签交换版本。主要记忆条件4事实、128个插入干扰Token，完整词表取argmax，非四选一。三个任务共享族身份，不能把它们合成384个独立族。Full探索能力及缺失键负对照先于确认检查。静态确认所有12条路径的接口门禁通过，不等于功能门槛通过。

|配置|ΔNLL 与同时校正区间|颜色 / 数字 / 方向（各256条、128族）|LAMBADA /64|联合门槛|
|---|---|---|---|---|
|full|0.00000 [0.00000, 0.00000] (n=64)|176 / 223 / 154|40|PASS|
|ghost2-112|0.00682 [0.00361, 0.01015] (n=64)|160 / 201 / 124|38|NOT_ESTABLISHED|
|ghost2-96|0.02205 [0.01582, 0.02859] (n=64)|128 / 159 / 107|37|NOT_ESTABLISHED|
|bass-112|0.00443 [0.00148, 0.00754] (n=64)|145 / 205 / 122|38|NOT_ESTABLISHED|
|bass-96|0.01490 [0.00943, 0.02123] (n=64)|125 / 173 / 99|37|NOT_ESTABLISHED|
|spar-64|0.24579 [0.20939, 0.29054] (n=64)|77 / 99 / 92|19|NOT_ESTABLISHED|
|sparr-64|0.21029 [0.17771, 0.24946] (n=64)|82 / 104 / 77|26|NOT_ESTABLISHED|
|sparr-112|0.00901 [0.00599, 0.01254] (n=64)|168 / 211 / 142|37|NOT_ESTABLISHED|
|sparfull-112|0.01076 [0.00678, 0.01554] (n=64)|171 / 217 / 159|39|NOT_ESTABLISHED|
|gradient-18|1.59076 [1.49583, 1.72443] (n=64)|58 / 0 / 15|2|NOT_ESTABLISHED|
|joint-18|1.58559 [1.52855, 1.64373] (n=64)|132 / 80 / 121|15|NOT_ESTABLISHED|
|gradient-21|0.43625 [0.40654, 0.46970] (n=64)|95 / 77 / 82|11|NOT_ESTABLISHED|

State维度在112/96等预算下对语言损失明显优于未训练Head裁剪，但记忆优势并非在每个任务/每种Head排序上成立：96维BASS的颜色与方向不普遍优于Joint18。不能将语言优势扩大为全面功能优越。Full实际NLL、PPL及各延迟/8事实次要结果保留在aggregate；能力不足的次要条件不用于证明压缩机制。

GHOST2使用锁定作者代码的逐样本 sum((H*C)^2)、逐层重新校准及soft surgery，再独立验收Native物理提取；FP32适配器、独立校准数据及推理库不同于原论文环境。`ghost`是作者legacy评分，不能替代primary `ghost2`。先前PhaseE/F能量代理不算完整GHOST复现。BASS按照论文Gramian/SVD/正交投影公式，主线B=ΔBtilde并对共享组Heads平均；这是明确的公式级实现假设。SPAR采用谱尾分配，SPAR-R使用独立256个LAMBADA完整词探测、rp8/k6；`sparfull`把保护层保持128，是简单加强floor参考，不是原SPAR-R或本项目新算法。非均匀参考当前padding到物理128，不能领取紧凑缓存或速度收益。

`discovery-v1/strong/highbudget`的早期BASS/SPAR为pre-Δ代理；主线为`discovery-weighted-v1`及正式确认。原始Git、标签和失败记录均保留，不能混合。GHOST2的16384是每层/每秩的校准window-bank Token数，并非总forward计算：4个秩×24层的当前实现重复完整model forward共1572864个Token实例，另有校验/局部递归；原作者activation-caching优化未复现。4096个不同源Token、实际墙钟和重复计算应分别计账。固定三个Random96种子全部保留，其中一个发现集语言NLL约15.48；独立投影路径核查最坏文档与Native物理路径一致，只能排除该检查覆盖的实现不一致，不能擅自宣布根因。

预定门槛：ΔNLL上界≤0.1、每项记忆相对Full下界≥−5pp，单侧α=.05/48，配对族/文档Bootstrap10000次。最佳保护Full层参考的点估计接近Full，但颜色/数字区间仍略越过−5pp，非劣性尚未建立；这与“平均损失已超过5pp”不同。没有按结果放宽门槛或追加同一确认样本。算法贡献判断：现有强方法已覆盖主要静态收益，新的普通排序算法NO-GO；功能保持基线及有限独立扩展CONDITIONAL GO。

## 公平比较的最终限定

State96优于Gradient18的结论是相近SSM缓存预算下的语言质量比较，不是相同参数量或相同计算预算：实际单模型/tier storage约493.52 vs410.42MiB。BASS保留Full投影、D与RMSNorm；动态Head对照也改变部分投影、D/归一化与读出。后面的Head-state-only参照专门检验这项混杂。GHOST Native静态坐标提取会裁掉不用的B/C卷积通道；动态Coordinate路径则保留完整Conv历史，二者在重新扩张的信息条件和缓存成本上不同。

本文LAMBADA是冻结的64条独立完整词子集，不是官方全测试集成绩；选择过程不是均匀抽样，不能直接与论文全量分数比较。所有训练/校准/确认确切样本、旧样本排除及复现SHA已核查，但不证明近重复或预训练去重。

![Static quality boundary](figures/static_boundary.png)
