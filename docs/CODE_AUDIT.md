# 第二阶段代码与历史证据审查

2026-12-03。原始归档只读，解包审查副本不属于新项目。旧 GitHub HEAD 与归档 base 均为 `3f155f04a589db9466796167e7bbc5785f6477b6`；归档 head block、M1 test 含额外未提交修改。文件与归档 SHA256、路径见 `reuse_manifest.json`，补丁见 `inherited_m1_uncommitted.patch`。全文件清单见 `legacy_inventory.json`。未把归档整体复制到新仓库。

**最终采用配置**：IEEE FP32、chunk256、`fp64_cumsum`原生Triton补丁；块级293/293、窄路径复验101/101，两尺度模型各7/7。以下“口径修正”和chunk16段落保留排查过程，均被后续结果否决，不能作为当前运行指令。原逐元素allclose在最终门禁中是强制条件。

## 复用范围

- `src/elastic_mamba2_head_block.py`：继承 M1 的固定选头、完整 Conv/SSM cache 及 head identity 设计；重写执行路径，直接调用官方 CUDA conv 和 Triton scan/update。投影与 Conv 全宽；仅 SSM head 和输出投影列 gather。权重与稠密 cache 不缩小，不能声称节省常驻显存。
- `src/mamba2_permutation_utils.py`：保留 layout/head index 工具；当前正式重排仅允许 ngroups=1，其他分组不得随意跨组。
- `src/allocation.py`：Phase13 的参数梯度乘权重 head score；只使用独立 train 校准数据。共享 B/C 无 head 独占分配，排除在 head score 外；梯度校准时间单列，非模型训练。
- Subhead block 已审查但不复用：无 inference cache API，逐 head scan；多组时单 head scan 无法承载原共享分组；不能作增量路径或加速基线。
- Phase15/16 的 anchor 分配逻辑作为历史固定先验。130M anchors `[0,1,5,15,20,21,22,23]`；48层模型按每个旧位置扩为相邻两层，事先固定，不以 test 优化。uniform 每层去2头，anchor 非 anchor 去3头、anchor 全宽，整数总预算一致。

## M1 进一步发现与修复

1. 原 Conv cache 文档宣称 native layout，但长度为 d_conv-1，官方 v2.3.2.post1 实为 d_conv。现在分配、prefill、step 均采用官方布局。旧 cache 拒绝直接加载。
2. 原 `_scan` 无 RMSNorm 时传 z，随后 `_finish` 再乘 SiLU(z)，cached prefill 双门控。现在所有 scan/update 返回未门控输出，finish 只门控一次。
3. 原 scan 将选中头重新按数量分组，而 step 按原 head ID 查 B/C；非连续选头可能不一致。现在每个选中头显式映射原 B/C 组；RMSNorm 也仅在原组中的保留通道内做归一化。多组窄宽是本项目明确的机制适配，非 MatMamba 官方训练语义。
4. 原 eager step FP32 readout 可与 BF16 out_proj dtype 冲突。新路径使用官方核并明确输出 dtype。
5. cache owner 记录固定 active set，拒绝未 prefill 的 decode、batch/dtype/device/layout 变化和未实现的 batch offset；offset=0 清零重置。当前不支持中途换宽，避免无意执行第三阶段研究。
6. 官方 Mamba2 step 对非默认 dt_limit、D_has_hdim 未完整支持；适配器显式拒绝，d_mlp!=0 同样拒绝。

## Phase13–24 的可用证据及限制

逐阶段详细静态审查继承 `history/shared-existing-results-audit.md`，本阶段补读源码关键评分、分组、重排、cache、取样、codec、timing 路径，并重新清点原始 CSV，未重复可信旧实验。

- Phase13–16：logical 质量对照；Phase16 `calibration_samples=eval_samples[:8]`，属于直接交叠。新 split 清单和运行断言修复；旧 PPL 不混入新主表。
- Phase17–18：全模型浮点误差不可仅靠放宽 tolerance 解释。归档 Phase18 原始结果确含53条 fail；所有正负样本都保留。先做 IEEE FP32、同精度 no-op/native 对照、逐层 trace，再区分数学重排与数值路径。
- Phase19–20：channel score 分布异质；subhead 慢路径不提供端到端加速证据，未作为主基线。
- Phase21：53个CSV，计数含 started/error/header-only/smoke，不能将36 functional行直接认作36个有效模型通过；继承审查识别35个有效 GOOD。旧 continuation 首 logits 来自未干预 prefill，不代表受干预第一步。新接口显式对齐实际目标位置。
- Phase22：状态范数不等同质量敏感性；负 loss、group弱结果和 validity 字段保留。未将这些结论用于 State Debt 新评分器。
- Phase23：一次清零后 full-width teacher forcing，非动态恢复。存储估算不是 packed bytes。
- Phase24：INT4 codes 仍用 int8，低秩编码读取 dropped state，清洁 cache clone 仍存活；不能声称免费重构或真实运行内存降低。部分运行3016行缺配对，INT8强基线保留；本阶段不实现新 codec。

## FP32 原生失败调查

初次运行关闭 PyTorch TF32 开关仍有约1e-5至1e-4的 scan/step relative L2，严格门槛失败。检查 Triton `language/core.py` 确认默认乘法精度独立受 `TRITON_F32_DEFAULT` 控制；改为 `ieee` 后已完成的样例约1e-7，未调整 tolerance。此项说明 Phase18 需要区分 Triton 与 PyTorch 的精度控制；并不宣称已解释全部历史53条失败。

## 130M模型级首次失败与验收口径修正

第一次模型级检查7项中5项通过；prefix16/128失败均保留。logits相对L2约1e-6；prefix16失败发生在**官方native自己**的整段Scan与分段Decode缓存比较（相对L2 1.31e-5、max abs .00295），prefix128失败在适配器参考RMS归约路径的中间层（相对L2 2.40e-6、max abs .02283）。

修复：适配器full-width直接调用同版本官方Mamba2.forward/step，避免为了恒等宽度额外改变分组展开、归一化及归约顺序。窄宽度仍使用已验收的gather核路径。修复后重新验收相关CUDA矩阵，而非修改其阈值。

官方native的不同prefill切分存在浮点运算顺序差异。对这项**native-vs-native分块敏感性**，保留原2e-5相对L2上限，并增加同为2e-5的`max_abs / max_abs(reference)`上限；原逐元素allclose结果同时输出，不能隐藏近零坐标失败。这里修订的是把相对误差的分母从可接近零的逐元素值改为张量无穷范数，不增加任何容差系数。独立FP64方程参考与错误索引负例必须另外通过，防止把bug归为数值噪声。Adapter与native相同执行切分的layer/cache/logits仍沿用原逐元素标准；完整历史按同一规范切分重算则要求bitwise一致。

该口径修订发生在任何正式benchmark之前，属于因原生对照揭示取消误差而进行的数值验收修订；首次失败不改写为PASS。它不证明跨任意分块bitwise不变，也不能宣称已解释Phase18所有失败。

## Scan分块阶段性诊断（chunk16方案最终否决）

范数诊断并未使第二次模型门禁通过：prefix16、layer16 native自身state相对L2=1.944e-4，其他大多数层约1e-7至1e-6。没有放行正式实验。独立FP64局部方程捕获两种native输入路径后，进行有限chunk256/64/16诊断；失败层A绝对值最大2072.93、单步|dt*A|最大15444.14、累计最大213727.22，符合大累计量相减可能损失精度的情形。

chunk16时该层full-scan对FP64相对L2=2.45e-7，mixed-prefill/step对FP64=2.82e-7，两种分块state差=7.12e-7；全部层native分块state相对L2约1e-7至1e-6。当时据此暂定官方支持的chunk16用于主实验与MatMamba固定tier（后续短prefix门禁失败，实际正式矩阵未采用），不修改权重或新增算法。该选择来自独立随机Token数值诊断，没有读取benchmark test质量选择超参数。

**最终验收恢复原逐元素allclose，同时保留2e-5相对L2与归一化max检查。** 早先近零分母诊断只是中间排查记录，不能作为放宽验收的理由。configs/gate.json保留原chunk256矩阵历史；configs/gate-stable.json登记当时的候选chunk16矩阵，最终已否决。需要重新通过CUDA矩阵、模型级与Full smoke才进入基准。

## Native CUDA precision patch after the incomplete chunk-size workaround

The chunk16 model rerun still failed at prefix1/3: layer16 state relative L2 was about 6.18e-4/7.61e-4. Formal benchmarks remained unstarted. The earlier chunk16 diagnostic was a local improvement, not a general fix.

The official chunk-state and chunk-scan kernels accumulate dt*A in FP32 and subtract cumulative values. The opt-in STATE_DEBT_SCAN_PRECISION=fp64_cumsum profile keeps prefix accumulation and subtraction in FP64, then casts the exponential input to FP32. State, readout, output and native one-token kernels retain their original precision and algorithm. Six official forward functions/kernels were extracted with an auditable diff in scan_precision.patch and the original license.

This is a numerical compatibility patch, not a State Debt method. It uses native Triton CUDA kernels, no CPU state update or Python history recomputation. Process-local bindings leave site-packages and other projects unchanged. Patched results must be labeled separately from completely unmodified official kernels, with their measured costs. All original failures remain available.
