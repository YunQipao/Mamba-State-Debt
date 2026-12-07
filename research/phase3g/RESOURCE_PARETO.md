# 实际资源与功能Pareto边界

证据：`analysis.json` SHA256 `ee04bf91683fb2e4baadd466091669f65c21f9851d86ac8ae8cba981d26e6cd0`；原始版本、环境、权重及 seal 指纹见 `EVIDENCE_SUMMARY.json`。全部结果为真实执行，未运行不作零值。

|静态配置|实际Conv+SSM MiB/batch1|单模型与tier唯一storage MiB|功能门槛|
|---|---|---|---|
|full|18.656250|492.056396|PASS|
|ghost2-112|16.394531|489.791748|未建立|
|ghost2-96|14.132812|487.527100|未建立|
|bass-112|16.406250|493.703613|未建立|
|bass-96|14.156250|493.516113|未建立|
|sparr-112|18.656250|493.891113|未建立|
|sparfull-112|18.656250|493.891113|未建立|
|gradient-18|14.015625|410.421936|未建立|
|joint-18|14.015625|410.421936|未建立|
|gradient-21|16.335938|451.239166|未建立|

这些是已经分配的tensor字节与去重storage，非FLOPs推算。State96与Head18的SSM核心同为13.5MiB；Conv是否保持完整历史导致总缓存略不同。均匀BASS仍保留完整输入/输出投影、Conv和模型权重，另存Q及执行buffer。GHOST Native坐标提取也切B/C投影与Conv通道。非均匀SPAR当前padding128，实际缓存仍Full大小，不把有效平均秩领取为实际缓存收益。表中单模型storage不是整套诊断进程的峰值；引用master、F/L/A、checkpoint、日志等共存时峰值更高。

本轮累计独占实验子进程墙钟 8267.668秒（2.297小时，含CPU/编译），记录到的竞争退出0次；守卫等待200.649秒含每次固定5秒空闲检查。NVML采样峰值15911MiB，利用率积分只覆盖启动采样后的区间，不能外推为全阶段GPU活跃时间或能耗。原始结果字节数以最终三方清单为准（analysis生成时快照161724243字节）。

预注册的State Dimension主确认候选没有同时通过冻结的语言+三任务记忆非劣性区间，按协议停止新的batch1/16/32部署时间矩阵。`execution.py`仅为准备好的条件原型，未运行的TTFT、TPOT、吞吐、Graph池和端到端时延均为NOT_RUN，不能拿旧阶段速度或理论维度下降拼接本轮质量。额外副本/旋转/转换/历史状态成本不能忽略；最佳保护层方案接近功能目标，但尚未取得已验收的紧凑执行闭环。

恢复计时是诊断子程序，gap计时含逐层输入记录和衰减诊断，不能算部署延迟。Full-gap时间按文档/gap去重，因为同一次参考被复用于多个case；不得把这些副本当重复计时。Local需完整prefix checkpoint+实际层输入；Partial需有限输入+Conv预热；Dormant保留互补分量后没有SSM容量节省。完整历史重算可用Token日志而不用checkpoint，但费用包含完整prefix+gap。动态升降维峰值、真实多会话容量和CPU总存储节省均未建立。

系统结论：活跃缓存减少是实测事实；同质量端到端加速、低总驻留显存与动态部署收益仍BLOCKED。停止新系统优势主张，不能据此说所有State Dimension压缩都不可能加速。

## 诊断成本与停止门槛

64个文档/gap去重后的完整gap分块重算中位数34.94ms。它是本轮诊断代码实际运行值，可能保留无用的历史输出计算，未开展公平热运行的最优恢复Kernel/完整请求测试；Local同样包含非必要输出，不能把这些计时当ReplaySSM最强状态I/O实现。Full checkpoint实际19562496字节（18.65625MiB），记录全部24层128-token局部输入9437184字节（9MiB）；两者与active cache须同时计账。Full token日志实际int64、128个gap Token为1024字节，完整prefix+gap为2048字节，但重算费用不同。

四篇Head-state-only参照的活跃Conv+SSM缓存14843904字节（14.15625MiB），与动态State96相同；保留Full参数和即时路径。其检查不构成新的同质量部署性能结果。总驻留显存还受Full权重、Q、临时tensor、allocator/Graph池及诊断分支影响，不能把active bytes直接当GPU可新增会话容量。

![Actual resource coordinates](figures/resource_coordinates.png)
