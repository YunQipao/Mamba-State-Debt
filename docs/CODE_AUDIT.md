# 第二阶段代码与历史证据审查

2026-12-03。原始归档只读，解包审查副本不属于新项目。旧 GitHub HEAD 与归档 base 均为 `3f155f04a589db9466796167e7bbc5785f6477b6`；归档 head block、M1 test 含额外未提交修改。文件与归档 SHA256、路径见 `reuse_manifest.json`，补丁见 `inherited_m1_uncommitted.patch`。全文件清单见 `legacy_inventory.json`。未把归档整体复制到新仓库。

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
