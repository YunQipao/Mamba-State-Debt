# Phase 3B-0R 冻结协议

继承私有 `553c34a`、Phase 3A 的门禁和 Phase 3B-0 的独立确认结果。固定冻结权重 Mamba2-130M/370M、单 A100、FP32/batch1、IEEE Triton、原 `fp64_cumsum` 补丁、原校准 Gradient 排序。GitHub 阶段 3B-0 发布版核对为 `5b498bf`。输入从 3B-0 探索集按原顺序抽取，属于工程配对样本。无需下载其他权重。

## 机制和验收

继承 `get_mamba2_layout`、`make_head_index` 和 `permute_mamba2_heads_`。按原始 head 与 B/C 组将输入投影的 z、x、B、C、dt 行和输出投影列提前打包，保留全部 Shared B/C。固定等额保留各原组，以原组计算 gated RMSNorm。官方 CUDA/Triton Conv、SSM step 和 SSD scan 保持使用。源文件 `src/phase3b0r_packed.py` 只支持本实验已验证的宽度和分组契约。

完整历史版仍投影并更新全部 x/Conv 行，缩小 z、dt、读出和 SSM，验证语义保持。紧凑版停止 inactive x/Conv 更新，活跃 head 和 B/C 在窄段继续更新。升宽时自然恢复用原 checkpoint 中的 inactive Conv 与 SSM。完整 gap 恢复在窄段保留原全宽 checkpoint 并记录实际 token，原地 SSD 重算。精确局部重放在窄段额外记录逐层输入，执行旧分块重放对照。后两者分别恢复全宽反事实历史和当前窄轨迹上的局部递归。

使用 `atol=.002`、`rtol=.0002`、相对 L2 ≤2e-5。CUDA 门禁覆盖 100%、三种窄宽度、非连续 Gradient 集合、静态 prefill/step/缓存、原始全模型与物理重排、动态升宽以及恢复，另有双组 B/C 的合成原生 CUDA 对照、缓存分支/重置和错误索引/缺卷积历史的负例。任一失败保存原报错并暂停对应路径计时。门禁之后先做 130M、再做 370M 剖析。原输入、原 GPU 模块和执行 Git 版本均封存。

## 矩阵和判定

- 先用 83% 宽度做计时微基准，隔离 Profiler 与同步热点计时。同模型 Native Full、Logical Narrow、紧凑版、完整 Conv 历史版、100% packed 控制。Profiler 仅作归因，记录形状、CPU/GPU 自耗时、launch、显存分配事件。真实流量计数需可用硬件计数器。
- 主配置约 83% / 128 token；辅助配置约 92% / 32 token、67% / 512 token。固定 512-token prefill、8-token 恢复观察窗。主配置对照 Native Full、Logical Narrow、Static Physical、Dynamic Physical、动态加完整 gap 恢复、动态加 Exact Local Replay。另测保持完整 Conv 历史、等优化的 100% packed 和只驻留物理窄层的静态模型。两项辅助配置限定 Native Full、Dynamic Physical、完整 gap 恢复。
- 每路径一次整请求预热，6 个输入逐条配对，主矩阵内按固定 seed 交错测时。满宽预打包、保持完整历史、独立静态另测，仍用相同 6 个输入。峰值按实测分配，权重按去重 storage 字节，双布局、token/逐层输入缓冲和临时分配分列。E2E 使用 CUDA 同步的真实 Python 墙钟，不含诊断/Profiler。分段事件另跑，首个样本标识预热阶段。打包列为模型级一次性时间和额外显存。此路径服务于固定宽度反复切换，首次请求须另扣打包成本。
- 质量检查只使用工程探索样本。主配置前 4 篇，辅助配置前 2 篇。分别报告 gap 平均 NLL、恢复 W8 NLL，完整 gap 恢复逐样本用原数值门限检查 logits。自然恢复与完整局部恢复的 W8 实际参考门槛为 0.02 nats/token。禁止用这几个样本改写历史 H1/H2。
- 主任务系统门槛为两模型相对 Native Full 的 W8 恢复请求中位数改善 ≥5%，配对文档 bootstrap 95% 区间下界 >0。另把同精度、完整历史、等优化 100% packed 路径作为更强效率参照，在它明显占优时把系统结论限定到基础实现。6 个输入的区间代表本机配对复测波动，不能推及其他服务负载。静态仅说明物理排布潜力。
- 恢复算法准入同时要求明显自然质量缺口、任何精确参考不能以合理资源满足目标、以及从实测组件得到明确可用时间预算。若精确全 gap 已占极小时间并达到应用门槛，则新算法 NO-GO。若稳态节省为负，停止算法开发。若相对优化 Full 的差距主要是 GEMV/CPU 驱动或带宽利用，需要系统证据再作下一阶段判断。无大规模 Kernel 或低精度实验，资源上限 6 GPU 小时。
