# 数值补丁严格复核

本文件是第二阶段复核，不包含State Debt新方法或H1–H5验证。结论适用A100、Mamba2-130M/370M、FP32、batch1的当前固定宽度路径。低精度、packed/varlen、其他架构及任意训练路径不能自动继承。

## 源码与数学边界

上游固定为Mamba commit `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec`。两份官方完整文件SHA与继承manifest相同。`review_precision_sources.py`独立重建六个函数的AST，只允许11处明确的dtype/exp变换，并验证helper、所有imports与全部顶层代码。完整可审查diff见`scan_precision_complete_derivation.patch`；它比较“从官方函数生成的摘录”与vendor文件，不冒充上游本来存在一个组合文件。

- `dt*A`乘法本身保留FP32，乘积随后转FP64；每chunk累计、累计差分保持FP64。
- `exp`输入在差分完成后转FP32；dt输出、状态、readout和输出仍为相应原精度。
- 单token官方CUDA/Triton update未改，没有CPU更新或Python历史重算替代增量验收。
- backward函数源码未修改，但其中重算调用绑定后的forward helper，因此它接收到的中间累计量改变；其余backward kernel仍有FP32读数。必须独立验证，不能从forward正确推导backward正确。
- 仅进程内绑定，site-packages和其他项目没有被修改。

## 独立CUDA验收

`review-forward-v1`：10组真实SSM尺寸输入，长度1/3/17/255/256/257/513，含非零初始state、强衰减、batch2/groups4；official、补丁、错误FP32-prefix三profile共30条。独立FP64逐步方程为oracle，补丁10/10通过原forward阈值（L2 2e-5及逐元素allclose）。最大output相对L2约1.20e-6，state约1.29e-5。official在255/256/257/513强衰减失败，错误prefix在255/513失败；未改写这些失败。默认autotune首次编译在准备限制配置前自行完成，保留完整结果，未重复可信矩阵。

`review-model-v1`：真实130M/370M、Full/Static/Random0/Anchor、265-token prefill255和521-token prefill513，默认生产kernel配置，logits、所有层输出和最终Conv/SSM缓存16/16通过。原模型门槛继续使用L2 2e-5及原逐元素标准，未放宽。

## 梯度及校准

`review-gradient-v3`使用单个官方候选tile限制数值审计编译，不用于生产吞吐结论。4组输入×3profile共12条，补丁满足**运行前冻结**的梯度200ppm及逐元素阈值。该新梯度门槛用于累计反向归约，不替换forward门槛。错误prefix负例在这些梯度形状未检出，False原样保存；不能声称它证明所有反向错误都可检出。

为补充实际范围与负例检验力，真实完整mixer另以FP64投影、causal Conv、逐步递归、门控RMSNorm和readout建立独立VJP：130M层0/4、370M层0/47，以及历史失败的130M层16，共5项通过；参数梯度最大相对L2约6.9e-6，错误input-gradient通道索引负例全部被拒绝。FP64循环仅为校准梯度oracle，不是部署incremental path。

两模型在原WikiText train8重新进行原grad×weight校准，完整排序与h-2/h-3 retained masks均与历史完全一致。新校准本体已预热，约1.40s/2.33s；旧348.70s/316.06s含首次JIT，不能混用为同条件推理加速。因mask未变，不重复旧质量矩阵。

## 成本

Full stateless prefill、同权重/输入、2次warmup、10次同步wall重复、无CUDA graphs：

|模型|长度|official p50 ms|patched p50 ms|比值|额外PyTorch peak bytes|
|---|---:|---:|---:|---:|---:|
|130M|128|50.556|51.263|1.014|24,576|
|130M|512|45.169|43.708|0.968|49,152|
|370M|128|84.053|86.200|1.026|32,768|
|370M|512|77.384|88.795|1.147|65,536|

精度成本测量在长缓存验收进程内，绝对allocator峰值还包含存活的验收输出/缓存；这里只解释相同进程条件下两profile的增量，不能称独立部署峰值。只10次且official先于patched，存在顺序、时钟及kernel选择噪声；小于1的比值不宣传加速。此为stateless prefill，不与旧cache-prefill+decode计时混为一表。原始10个样本及allocator峰值保留，不能把dtype字节推算当实测显存或把局部组件当端到端收益。

## 使用与失败记录

当前接受的profile必须同时有IEEE Triton、实际绑定、源码/库/模型SHA与对应门禁。新provenance从绑定派生effective profile；仅设置环境变量不算已执行补丁。`review-model-v1`旧环境profile字段误标，原件保留，原始三个active bindings均指向`ssd_precision_cuda`及其已记录SHA，实际补丁数值路径可据原始证据识别，不能回填伪装成原标签正确。

梯度v1因其他GPU任务出现而只停自身；v2的0进程误判在GPU tensor建立前发生，未产生梯度结果。已修正ownership probe和串行控制器；所有失败、部分记录、源版本和日志保留。进一步范围外发现问题时重做对应验收，而不是扩大本报告的结论。
