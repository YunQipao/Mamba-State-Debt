# 第二阶段验收报告

日期：2026-12-03（Asia/Shanghai）。状态：**PARTIAL**。原生CUDA前置验收和两尺度、两类任务的既定小型正式矩阵完成；不宣称完整论文复现或完成记忆恢复研究。未实现 IDEAS.md 新方法，未执行 H1–H5，阶段在此停止，等待用户审核。

## 正确性检查

- 最终原生CUDA块级门禁293/293；窄模型优化定向复验101/101；130M及370M模型级各7/7；实际固定窄宽度补充16/16。独立FP64方程参考、官方ReplaySSM端口4/4及Freeze/Zero/Decay/Shadow/FixedReplay接口检查通过。正负例和逐层/Conv/SSM/logits数值见原始cases。
- **使用数值补丁**：IEEE + chunk256 + `fp64_cumsum`。仅官方Triton forward累计dt*A及差分使用FP64，状态/输出保持原精度，单Token原生CUDA更新未改。官方未修改路径及chunk16短prefix失败完整保留，不能以CPU/Python历史重算代替本次CUDA验收。
- 原阈值逐元素allclose和relative L2保留；未通过放宽阈值消除失败。FP32/BF16、groups1/4、batch1/2及cache负例范围不等同覆盖所有未来模型/硬件。

## 来源记录检查

原始provenance有28份commit字段为空，dirty=False也无效：tar保留macOS UID导致服务器Git拒绝读取，旧记录器忽略错误。原件未修改。独立addendum对29份记录逐源文件SHA256核对，29份精确匹配历史已提交源码，全部config hash有效。canonical reproduction commit用于重现相同源码，不能证明当时实际HEAD或dirty状态；不得宣称原始Git记录完整。未公开新仓库的一处旧导出脚本服务器路径已从可公开历史清理，原始提交历史及映射另存private Git bundle。新项目根目录及.git所有权已修复，同步使用--no-same-owner，新记录器遇Git错误立即停止，metadata正负回归另存。该记录缺陷计入PARTIAL。

## 公平性及数据泄露检查

校准train8篇、validation16篇、最终WikiText test57篇×256预测tokens；LAMBADA正式128例。最初能力smoke的4篇Wiki及16例LAMBADA在正式矩阵前整体隔离，无按质量过滤。文本/token精确交叠、smoke与正式交叠均0。冻结revision、样例/token指纹与配置hash；近重复及预训练污染未获证明排除。所有同权重策略固定输入、窗口、配对样例；Gradient只用校准8篇，Anchor沿用历史固定先验，没有测试集调参。

## 原生Mamba2正式基准

2种规模×7策略×(57+128)=2,590条原始结果。FP32，batch1，30次同步wall计时（5次warmup），prefill128/decode32；没有CUDA graphs。130M head预算528/576，370M1440/1536，Anchor与uniform整数总预算匹配。质量是teacher forcing；LAMBADA为last-word多子词全部argmax匹配，使用teacher-forced目标前缀，非完整官方任务分数或自由生成分数。自由生成只列独立能力smoke。

|模型|策略|Wiki PPL|LAMBADA|Decode tokens/s|PyTorch peak MiB|Cache bytes|
|---|---|---:|---:|---:|---:|---:|
|130M|full|24.802|50.78%|54.18|528.3|19,562,496|
|130M|static_prefix|37.974|22.66%|35.78|532.6|19,562,496|
|130M|random seed 0|2969.108|27.34%|35.86|533.0|19,562,496|
|130M|random seed 1|57.424|19.53%|36.10|533.3|19,562,496|
|130M|random seed 2|70.241|11.72%|35.91|533.7|19,562,496|
|130M|gradient|30.444|22.66%|35.57|541.8|19,562,496|
|130M|anchor|28.917|40.62%|39.87|538.9|19,562,496|
|370M|full|16.808|62.50%|27.47|1514.0|52,101,120|
|370M|static_prefix|25.211|53.91%|18.78|1522.3|52,101,120|
|370M|random seed 0|25.603|53.91%|18.56|1509.3|52,101,120|
|370M|random seed 1|30.834|48.44%|18.33|1510.2|52,101,120|
|370M|random seed 2|38.919|23.44%|18.39|1510.2|52,101,120|
|370M|gradient|19.642|52.34%|18.84|1518.4|52,101,120|
|370M|anchor|19.286|47.66%|20.67|1510.7|52,101,120|

窄模型当前实现的实际decode均慢于Full。投影/Conv完整、SSM所选heads真实执行、RMSNorm/readout裁剪，但保留完整权重和稠密cache；gather/scatter/Python开销计入。缓存字节无节省，不将head数量或理论FLOPs当实际加速。计时不包含梯度校准；两模型校准单列见summary及calibration.json（不是训练优化）。

|模型|策略|Continuation NLL|KL(Full‖候选)|Top-1 agreement|配对ΔNLL 95% CI|
|---|---|---:|---:|---:|---|
|130M|full|2.8947|0.0000|1.0000|[0.0000, 0.0000]|
|130M|static_prefix|3.3466|0.4514|0.6414|[0.4018, 0.4494]|
|130M|random seed 0|7.4498|4.9002|0.4206|[4.3769, 5.2244]|
|130M|random seed 1|3.7620|0.7007|0.5927|[0.8014, 0.8813]|
|130M|random seed 2|3.9375|0.9887|0.5069|[1.0070, 1.0749]|
|130M|gradient|3.1150|0.2218|0.7339|[0.1901, 0.2202]|
|130M|anchor|3.0965|0.1706|0.7726|[0.1409, 0.1671]|
|370M|full|2.5119|0.0000|1.0000|[0.0000, 0.0000]|
|370M|static_prefix|2.8964|0.4068|0.6755|[0.3816, 0.4327]|
|370M|random seed 0|2.9794|0.4783|0.6417|[0.3946, 0.4480]|
|370M|random seed 1|3.0795|0.6792|0.5984|[0.5693, 0.6463]|
|370M|random seed 2|3.2751|0.8589|0.5720|[0.7872, 0.8921]|
|370M|gradient|2.6960|0.1596|0.7950|[0.1426, 0.1696]|
|370M|anchor|2.6599|0.1295|0.8143|[0.1253, 0.1501]|

CI为2,000次文档配对bootstrap，不是训练seed不确定性；accuracy配对CI保存在native_summary.json。Random三个mask seed全部保留，均值/样本标准差见mask_seed_statistics.json。130M seed0极端退化没有剔除；同一mask的物理裁剪与独立“完整原生状态更新+选中RMSNorm/readout”参考一致，固定窄宽增量/cache检查通过。现有证据不足以解释具体重要head或断言新的State Debt科学发现；未利用该异常更改正式协议。

## MatMamba官方checkpoint固定tier推理

官方代码commit锁定，原模型模块及官方130M/370M权重，无训练复现；调用项目全局数值补丁，同样先native增量门禁。补充cache审计另见matmamba-cache-gate-final，逐层Conv/SSM最终cache、克隆隔离与prefix1/128。GPT-2 tokenizer、FineWeb预训练，与原生Mamba2的NeoX/Pile不同，**本表PPL独立解释**。同一源文本窗口经NeoX解码后GPT-2重新编码，token数不同，不混排排名；各tier同token比较，2,000次文档配对统计独立保存。

|模型|tier分母|Wiki PPL|LAMBADA|Decode tokens/s|Cache bytes|
|---|---:|---:|---:|---:|---:|
|130M|1|35.563|28.91%|42.17|19,562,496|
|130M|2|40.872|31.25%|42.11|19,562,496|
|130M|4|47.726|23.44%|42.07|19,562,496|
|130M|8|58.080|18.75%|42.01|19,562,496|
|370M|1|24.278|40.62%|21.45|52,101,120|
|370M|2|27.504|35.94%|21.41|52,101,120|
|370M|4|32.479|28.91%|21.33|52,101,120|
|370M|8|39.168|23.44%|21.30|52,101,120|

## ReplaySSM与状态接口

官方output-only Triton kernel的独立导入/API端口，非完整vLLM集成或论文端到端复现。以下是A100 batch1、P64/N128、窗口8、16步预计算输入的warm-cache SSM组件，30次重复；包括ring元数据、flush、写回。不能外推为完整语言模型加速。检查state/output相对L2及max error；原始每步CUDA event与含初始化/派发wall均保留。

|heads|组件|平均每步CUDA ms|Checkpoint bytes|Input/ring buffer bytes|
|---:|---|---:|---:|---:|
|24|native|0.5123|786,432|0|
|24|replay|1.0993|786,432|54,052|
|32|native|0.5127|1,048,576|0|
|32|replay|1.1148|1,048,576|70,692|

Freeze、Zero、Decay-only、Shadow、固定hidden输入重放与完整模型重算仅完成既有机制接口正确性/成本记录，没有开展新恢复方法或Full→Narrow→Full系统研究。SkipRNN/VCRNN只称机制适配。CHASE官方代码/权重未确认，官方训练模型复现BLOCKED；ESSH/ESSSM保留文献参考。没有以简化冻结实现冒称这些论文完整复现。

## 资源与失败记录

原生正式矩阵wall合计 1556.66秒（0.432小时），包含校准、评估和计时，不是纯kernel时间；MatMambawall 789.52秒（0.219小时）。全部可计量run wall、初次JIT、失败/中断与监控覆盖见resource_accounting.json。未保存summary的中断不能当零成本。单GPU桌面任务workspace创建至审计的全部elapsed作为包含失败、编译及等待的项目GPU占用保守上界，另列最早provenance观察窗口；两者都不等于实测GPU active计费。

PyTorch峰值只覆盖allocator；独立NVML 1秒监控从原生130M中途开始，最高观测不是整个阶段精确峰值。没有完整阶段功率积分。NVML覆盖期最高观测15507.0 MiB；任务workspace起算的单GPU elapsed保守上界2.453小时，低于50小时预算。其他项目占GPU时只停止自身运行，正式计时检查进程独占；不影响他人任务。

保留官方数值误差、TF32、分组、M1 cache错误、环境依赖、网络、资源争用、所有旧Phase18失败与当前失败；failure_inventory只汇总机器可读cases，原始日志及历史审查另保留，不以最新PASS覆盖旧FAIL。

## 阶段判定与待办

**PARTIAL**：可复现的CUDA验收、固定宽度主对照、两尺度两任务矩阵已经完成；公开前仍需用户审查。未完成：CHASE官方复现、ReplaySSM完整serving复现、严格独立的大样本记忆召回基准、BF16学习权重两尺度正式质量矩阵、未修改官方kernel通过严格验收、第三方kernel移植的跨机器复验。短记忆选择题虽然4个模板均正确，只有4个独立模板，不能当32例记忆科研结果。

第三阶段建议仅列入审核议程：先在已验收接口上预注册固定换宽日程与可恢复窗口；再区分已有同轨迹replay/shadow与跨层输入轨迹偏差；最后审查历史信息可用性及全部缓存/重放成本下是否存在研究空间。严格沿用IDEAS.md H1–H5原文，不新增或修改假设。本阶段没有执行这些实验。

本机与服务器仅同步新项目；公开Git禁止权重、数据、私钥、token及服务器连接信息。只制作新仓库commit，不执行public push或force push。用户审核通过并明确授权后才公开推送或进入第三阶段。
