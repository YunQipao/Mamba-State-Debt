# 历史误差分解与预测增量

**代数分解与独立FP64局部检查通过；新的解释/预测规律未达到冻结标准。** 不把恒等式、Oracle相关性或显著但过小的提升称为新理论。

对同一个Head、固定实际局部输入，Mamba2在Conv/SiLU之后满足

`S_t = a_t S_(t−1) + dt_t x_t B_t^T`，`a_t = exp(A_head dt_t)`。

因此gap末状态为`P × product(a) + sum_k(product_after_k(a) × dt_k x_k B_k^T)`。同一Head的State坐标共享标量衰减；不能为不同坐标赋予独立遗忘速度。固定Q可与标量衰减交换，是已知性质，不是新定理。B/C映射在Conv/SiLU之后投影，Shared B/C、Head坐标、Norm耦合不能忽略。

在固定实际局部输入下，Zero丢失的互补状态包含两项：压缩前prefix互补状态的衰减值，以及gap未写入的互补值。Decay Dormant保留前者但仍缺后者；Local Replay补回两者。不同计算轨迹间还存在`P × (product(a_L)−product(a_F)) + (writes_L−writes_F)`，此处dt、B、C、Conv、Gate与Norm均可随上游输入改变，不能套用固定输入的噪声递推来宣称跨层精确性。

向量定义`u=A−L`、`v=L−F`，则`A−F=u+v`，平方误差为`||u||²+||v||²+2<u,v>`。记录交叉项和余弦，不把两个范数直接相加。feature_arithmetic记录了所有层的两种恒等式残差；Discovery各配置首文档的首/中/尾层另用独立FP64逐步递推核查。该参考门禁全部通过，未依靠放宽容限。

记录的readout轨迹偏差是**Full局部读出对L与F轨迹的差异**，不是单独D项的因果归因。状态L2、C偏差、写入差、prefix衰减差也不唯一决定NLL。D改变Conv相关即时读出，经下游输入影响递归状态，不能称无历史通路。

## 冻结预测的独立确认

Discovery24篇×32配置，按文档五折CV选择ridge系数，lambda仅.1/1/10；signed-log1p和标准化仅拟合Discovery。Confirmation160篇×4固定配置，按文档聚类，不把640条件当独立文档。目标为恢复后W8 L−F。所有Oracle特征截止gap末，不含未来标签，但需要未执行Full反事实，**不是可部署预测器**。

|参考|参考RMSE|机制Oracle RMSE|相对RMSE改善，校正区间|冻结门槛|
|---|---:|---:|---|---|
|可观察gap质量/位置等|.250490|.225942|9.800% [5.591%,14.586%]|通过|
|另加Full gap ΔNLL/KL|.239783|.225942|5.772% [2.506%,9.628%]|通过|
|另加总状态L2/能量|.237286|.225942|4.781% [1.744%,8.285%]|未达到5%|
|Discovery固定配置均值|.228368|.225942|1.062% [−2.532%,4.645%]|未排除无增量|

四比较Bonferroni、10000次文档Bootstrap，必须对全部参考达到点改善≥5%且区间下界>0。配置均值参考在Confirmation前追加并冻结，是更严格的参考，不能在失败后删除。主结论为**UNSUPPORTED_INCREMENT**。

原历史文件只保存Gradient顺序，没有连续分数，本轮用序数代理并明确局限；不能声称超越精确Gradient强度。32种Discovery干预到4种选定确认配置，也不能概括为对任意弹性策略的预测泛化。

Mac NumPy2在矩阵乘法中产生FPU警告，但输出均有限；Linux NumPy1.26独立重拟合冻结系数，最大差异2.27e−14，主统计最大差异1.67e−16。未替换原锁、重调lambda或改变判据。见prediction-math-audit.json和primary-analysis-linux-v1.json。

**判定：** 已知状态方程能组织可靠诊断，但本轮不足以建立超越普通损坏、状态误差与配置均值的新解释理论。停止新的轨迹预测器/算法投入；保留原始层误差供复用。
