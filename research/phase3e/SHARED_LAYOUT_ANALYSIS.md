# 共享连续布局：参数零副本成立，部署收益尚未闭环

原型先同步重排每层Head与z/x/dt、Conv、A/D/dt_bias、Norm及out_proj；层的执行顺序未改变。随后保留一个Full参数storage，以连续前缀/合法strided view建立tiers。支持范围为130M、FP32、ngroups1、固定headdim64。设备/精度迁移或反序列化之后必须重新绑定并检查alias，不能假设nn.Module.to永远保留这些别名。

|Heads|Full参数唯一字节|含全部索引/A等buffer唯一字节|所有投影/Conv storage alias|
|---:|---:|---:|---|
|24|515958528|516314112|True|
|20|515958528|516263808|True|
|12|515958528|516163200|True|

这不是逻辑mask或只算view.numel：按底层storage指针和nbytes去重。原Packed Full/Narrow保留真实投影副本；本轮共享tiers没有复制这些矩阵，但完整Full权重仍驻留。独立物理83%模型权重更少，不能只对Packed Full声称部署容量优势。

## 同优化静态请求

128 Prefill＋128 Decode，GPU固定Token、9次热重复；warm-up、CUDA同步，首次调用/捕获单列。各配置独立进程；全部Graph与Eager完整请求logits/cache门禁通过才计时。Oracle/参考Tensor在计时前释放。Eager仍有Graph池驻留，peak按这个实际场景计，不能当Eager-only峰值。

|batch|引擎/Heads|模式|暖TTFT ms|TPOT ms|请求ms|峰值GiB|唯一权重+buffer MiB|缓存MiB|
|---:|---|---|---:|---:|---:|---:|---:|---:|
|1|native/24|graph|33.575|0.919|153.767|0.532|492.056|18.656|
|16|native/24|graph|43.793|1.919|293.919|0.904|492.056|298.500|
|1|packed/24|graph|37.807|0.828|143.276|0.891|837.048|18.656|
|16|packed/24|graph|47.062|1.821|284.999|1.562|837.048|298.500|
|16|physical/20|graph|71.744|1.834|308.981|0.795|437.633|249.000|
|16|shared/12|graph|41.364|2.961|427.142|0.885|492.252|150.000|
|1|shared/20|graph|39.871|1.214|197.326|0.545|492.348|15.562|
|16|shared/20|graph|42.938|3.459|491.999|1.111|492.348|249.000|
|1|shared/24|graph|34.627|0.827|143.012|0.553|492.396|18.656|
|16|shared/24|graph|47.037|1.815|283.629|1.237|492.396|298.500|

全部20个Eager/Graph测量点、CUDA流时间、tokens/s、冷/暖语义和重复区间保存在analysis.json。区间仅为本次会话重复，不是跨机器/多seed。此表全部是未训练原Gradient映射；不能把它的速度与另一个已训练Joint模型质量拼接。50%点未做本轮质量确认，也不能拿其速度配83%质量。

## 动态与瓶颈

动态只比较已有Freeze：Full128→Narrow32→Full32，独立已验收Packed路径交叉核查全部logits/cache，B1/16；不是动态训练。共享权重但保留Full dormant buffer＋compact active，实际字节与时间如下：

|batch|缩宽|请求中位ms|active MiB|额外Full buffer MiB|
|---:|---|---:|---:|---:|
|1|False|1119.591|18.656|0.000|
|1|True|1279.256|15.562|18.656|
|16|False|1184.988|298.500|0.000|
|16|True|1336.829|249.000|298.500|

切换、gather/scatter单项带同步的孤立诊断及同输入gap/post NLL在原始rows；主请求不含这些额外计时同步。没有干净恢复checkpoint/Replay，因此buffer账本不是精确恢复账本。旧4R partition可移除冗余active副本，不能把当前双buffer当理论下界；保留所有休眠状态后也不等于总状态容量减少。

原始Full投影布局为分段z/x/B/C/dt：窄view需要4次linear、2次Conv并拼接激活；Full只需1次投影/1次Conv。下面为Profiler诊断，不能代替主计时：

|路径|5步CUDA kernel事件|Kernel事件总μs|
|---|---:|---:|
|packed/24|980|9483.1|
|shared/24|980|9482.5|
|shared/20|1940|18239.7|

可消除项：tier权重副本、部分cache冗余；布局项：分段GEMM、Conv拆分/拼接、切换索引；硬件项：A100/FP32/小batch启动与非理想shape效率；信息项：可逆时休眠历史或重算数据必须实际保存/计费。不能将所有慢点归为架构固有，也不能把减少Head当真实加速。

本轮独立物理窄点为Native；历史Phase3D已有更快Packed窄点，因权重/输入不同不并表，不能据本轮否定所有物理缩宽。后续系统判断必须补同输入Packed窄强对照。尚未把训练后的Adapter接入共享执行，未测多宽Graph池同时驻留/量化Full/独立小模型/真实serving。参数共享得到验证；同质量、同精度、同优化的弹性部署尚未成立。
