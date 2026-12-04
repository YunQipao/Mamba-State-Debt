# Phase 3B-0R 物理缩宽 CUDA 正确性

原容差 `atol=.002`、`rtol=.0002`、相对 L2 ≤2e-5。两个新路径使用同一冻结模型权重及 Gradient head 集合。每个已测层均对比真实 CUDA 的预测和对应缓存。

|模型|项目|最大相对 L2|
|---|---|---:|
|130m|100_percent|0.000e+00|
|130m|grouped_cuda|1.608e-07|
|130m|w83-g128|1.597e-06|
|130m|w92-g32|6.897e-07|
|130m|w67-g512|1.072e-06|
|130m|physical_permutation|2.042e-06|
|130m|full_gap_scan|1.640e-06|
|370m|100_percent|0.000e+00|
|370m|grouped_cuda|1.451e-07|
|370m|w83-g128|7.455e-07|
|370m|w92-g32|1.308e-06|
|370m|w67-g512|9.135e-07|
|370m|physical_permutation|1.625e-06|
|370m|full_gap_scan|1.690e-06|

100% 路径对照 Native Full，完整物理重排通过逆序映射核对全部 Conv/SSM 缓存。三种宽度的门禁验证固定窄 prefill、step、缓存、分支/重置和动态升宽。双组 CUDA fixture 对照原 group-aware 逻辑参考。错误 head 映射和清除 Conv 历史两个负例均触发失败。

保留完整历史的版本连续记录全部 x/Conv，控制后续读取未激活 head 的历史差异。紧凑版的原位升宽保留 inactive 部分的旧历史，独立控制使用逻辑参考中手工恢复 inactive Conv 到同一 checkpoint。两种参考分开比对。

干净全宽 checkpoint 重用到 SSD 重算，算后与 Native 串行 token 路径比较全部状态和续接 logits。正式质量的每条重算输出再次与 Native Full 比较。源代码的 `fp64_cumsum` 绑定和校准/权重文件在各 GPU 运行的来源记录中验证。

## 复算

执行配置在 `configs/phase3b0r*.json`，实跑命令与各阶段提交见私有 provenance 和队列日志。使用原实验源提交和原私有数据复现，输出到新目录。对已经同步的封存目录重算统计和图表时，无需启动 GPU。

```bash
python scripts/analyze_phase3b0r.py --results results/phase3b0r \
  --output results/phase3b0r/reproduced-analysis
```
