# Phase 3B-0R 性能剖析

以下每个 profiler 窗口为 4 个已预热的 decode token。启动次数合计 `cudaLaunchKernel` 和 `cuLaunchKernel`。CUDA stream Event 区间包含驱动的提交空隙。独立的未剖析 8 步复测用于稳态比较。

|模型|路径|未剖析 ms/token|CUDA stream ms/token|启动数|索引/复制 CPU ms|矩阵 CPU ms|分配 CPU ms|Conv GPU ms|SSM GPU ms|RMSNorm GPU ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|130m|full|18.276|18.272|780|1.004|4.535|4.279|0.287|0.365|0.641|
|130m|logical|33.741|33.697|3084|19.006|4.464|9.893|0.373|0.508|0.762|
|130m|physical|17.739|17.735|588|0.064|4.398|4.071|0.373|0.437|0.806|
|130m|physical_preserve|17.680|17.675|588|0.072|4.362|4.155|0.371|0.438|0.783|
|130m|packed_full|17.418|17.413|588|0.066|4.338|4.067|0.365|0.458|0.799|
|370m|full|36.486|36.481|1548|0.129|9.523|8.573|0.604|0.760|1.219|
|370m|logical|67.695|67.690|6156|36.572|8.914|18.183|0.755|1.058|1.487|
|370m|physical|35.195|35.190|1164|0.069|9.055|8.127|0.752|0.932|1.513|
|370m|physical_preserve|34.318|34.311|1164|0.068|8.926|8.039|0.753|0.928|1.499|
|370m|packed_full|34.795|34.788|1164|0.069|9.344|8.303|0.753|0.956|1.536|

Profiler 的算子自身时间、分配和 CUDA API 计数只用于归因。矩阵的实际输入形状与分配细项保存在原始 `operators.json`。同模型所有 profile 路径共享已有全宽模型。工作集驻留变化由独立静态测试与真实动态算子比较。

|模型|路径|投影矩阵 out×in|输出投影 out×in|Conv 权重 channels×taps|SSM head×head_dim×state|活跃缓存 MiB|
|---|---|---:|---:|---:|---:|---:|
|130m|packed_full|3352×768|768×1536|1792×4|24×64×128|18.66|
|130m|physical|2836×768|768×1280|1536×4|20×64×128|15.56|
|130m|physical_preserve|3092×768|768×1280|1792×4|20×64×128|15.66|
|370m|packed_full|4384×1024|1024×2048|2304×4|32×64×128|49.69|
|370m|physical|3739×1024|1024×1728|1984×4|27×64×128|41.95|
|370m|physical_preserve|4059×1024|1024×1728|2304×4|27×64×128|42.19|

预打包消除逐 token 切片、权重复制及重复 head 验证。紧凑版实际缩小投影、Conv、SSM 与 RMSNorm。保持完整 Conv 历史版缩小活跃递归和部分投影/读出，并保留全部 x 历史与 Shared B/C。小模型 FP32/batch1 的 GEMV 工作集和 Python/launch 成本会掩盖部分形状收益。更强推断以 100% packed 控制为准，形状变小不能直接解释为 GPU 时间节省。

## 瓶颈归属

- 可消除的冗余。紧凑版跳过无需使用的 z、x、dt 行和 inactive depthwise Conv。完整历史版以额外 x/Conv 保持旧语义。两版都预计算 `-exp(A_log)`。
- 旧布局开销。逻辑路径逐 token 构建索引、派发复制与 scatter。物理路径在切换边界搬运状态，稳态直接使用预打包权重及连续活跃缓存。
- 本工作负载的效率限制。batch1 FP32 仍要派发逐层算子，共享 B/C、残差宽度、词表读出也保持。两种宽度共用这些成本。Packed Full 控制区分了这些成本和物理宽度的边际效应。真实跨负载硬件上限没有在本实验中测定。
- 恢复成本。全宽 checkpoint 的驻留、活跃状态布局转换、记录 token 和完整 gap SSD 扫描单独计价。Profiler 的分配和显式复制与整请求 CPU/设备同步时间分别记录。

## 硬件计数器

Nsight Compute 首个 DRAM/L2 采样约 353 秒后仍无输出。终止前查询到设备利用率 0%，没有项目计算进程注册到 GPU。只停止了本次采样的自有进程组。保留终止前进程状态、返回码与空输出文件。内存访问分析以实际张量形状、PyTorch 分配事件和显式索引/复制调用为准。

## 研究对照

- MatMamba 从训练得到嵌套宽度接口。这里固定既有 Mamba2 权重和 Gradient head 集合，验证连续预打包、全宽恢复和等优化 Full。 [论文](https://arxiv.org/abs/2410.06718) · [作者代码](https://github.com/GenRobo/MatMamba)
- Mamba-Shedder 研究部署前的物理剪枝。本阶段额外计价同请求内变宽的保留历史、双布局和恢复。 [论文](https://arxiv.org/abs/2501.17088) · [Intel 作者代码](https://github.com/IntelLabs/Hardware-Aware-Automated-Machine-Learning/tree/main/Mamba-Shedder)
- PerfMamba 在 64–16,384 token 序列上定位 Mamba-1/2 的运行和存储开销，再剪除低活跃 SSM 状态。这里改变 head 宽度，对照同一预打包路径，并计入全宽回切与历史恢复。公开论文索引没有登记作者仓库，GitHub 仓库名检索没有命中。 [论文](https://arxiv.org/abs/2511.22849)
- Mamba2/SSD 提供分块递归，ReplaySSM 用 checkpoint 和同轨迹状态输入减少 I/O。本阶段的全 gap 基线从已存 token 重新生成全部层输入，处理因变宽造成的反事实差异。 [Mamba2 论文](https://arxiv.org/abs/2405.21060) · [官方 Mamba](https://github.com/state-spaces/mamba) · [ReplaySSM](https://arxiv.org/abs/2610.13778) · [作者代码](https://github.com/Johnny-Liou/ReplaySSM)
- CHASE 关注循环深度跳过引起的空洞及训练适配。已有的输入驱动状态裁剪研究也提示静态预算只能覆盖部分场景。vLLM Mamba2 的 exact-replay 提案讨论多 token scan 与逐步 decode 的数值一致性。本阶段保留冻结模型、FP32 和原 CUDA 数值门禁。 [CHASE v2](https://arxiv.org/abs/2607.10110v2) · [状态利用率研究](https://arxiv.org/abs/2607.11796) · [vLLM RFC](https://github.com/vllm-project/vllm/issues/55524)
