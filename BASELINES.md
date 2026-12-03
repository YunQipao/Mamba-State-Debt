# Phase 2 — Baselines and Benchmarks

日期：2026-12-03（Asia/Shanghai）。执行范围：既有方法、固定宽度、增量正确性、统一 benchmark。IDEAS.md 的新方法、风险估计、控制器、F/L/A 轨迹分解及假设 H1–H5 均未实施。阶段状态以文末实际结果为准，计划不等于完成。

## Baseline List

|核心基线|论文/状态|官方代码与锁定版本|复现方式及预期行为|比较限制/当前状态|
|---|---|---|---|---|
|MatMamba|[2024预印本](https://arxiv.org/abs/2410.06718)，未将未核实 venue 写成正式发表|[GenRobo/MatMamba](https://github.com/GenRobo/MatMamba)，原 ScaledFoundations URL 重定向；`3233d4c7e7652ec13f203eb7b03f339c181660f6`|官方130M/370M权重及原始模型模块，固定 tier 1/2/4/8。先 native forward/prefill/step，再质量和实际计时|官方 checkpoint 推理复现，非从头训练复现。GPT-2 tokenizer、FineWeb训练、实际架构参数需实例核对；独立表，不与 Pile Mamba2 raw PPL 混排。无中途换宽恢复实验。|
|CHASE|[v2预印本](https://arxiv.org/html/2607.10110v2)，2026；正文3.2/5.3/5.4核查|正文首页仍称代码将公开；未确认可用官方仓库/权重，commit留空而非捏造|只把缺失更新/冻结语义列为 Mamba2 机制对照；不训练 looped 模型、不冒充完整复现|loop-depth、参数共享、训练适配与冻结head宽度不同。官方复现暂受代码/权重可用性阻塞；训练成本不能记作零。|
|ReplaySSM|[2026-10预印本](https://arxiv.org/abs/2610.13778)|[Johnny-Liou/ReplaySSM](https://github.com/Johnny-Liou/ReplaySSM)，`73a9592e9d8a2268620e8883a82f5cec7442ed36`|提取官方 output-only Triton kernel 与配置，数学核不改；独立导入/API端口，核对官方 selective_state_update，记录checkpoint及input buffer实占字节|这是官方kernel组件复现与接口适配，非完整 vLLM serving/论文吞吐复现。A100与作者更高batch硬件不同；不把kernel结果当端到端加速。|
|Skip RNN / VCRNN 机制族|[Skip RNN](https://arxiv.org/abs/1708.06834)，ICLR2018；[VCRNN](https://arxiv.org/abs/1611.06188)，ICLR2017|[Skip RNN作者入口](https://imatge-upc.github.io/skiprnn-2017-telecombcn/)，原网络未checkout；VCRNN代码未核|统一Mamba2上的 Freeze/部分更新接口测试；固定外部mask，不训练原论文学习门控|明确属于机制级适配，不能声称重现原RNN网络/成绩。低成本必要对照，非当代同架构强模型。|

这四组分别覆盖联合训练嵌套宽度、缺失历史训练适配、同轨迹精确重放、递归冻结。不会为数量加入无关模型。待核官方复现不进入同权重竞争主表。

## 最近12个月检索与更新

实际检索窗口：2025-12-03至2026-12-03；2024及更早条目因直接相关保留。检索时间2026-12-03。查询包括 SSM dynamic width/state recovery/cache-hole/elastic inference/replay checkpoint、MatMamba weights、CHASE code、spectral hybrids。原文与作者仓库优先；搜索摘要只作发现线索。

- [ESSH v2](https://arxiv.org/html/2609.32486v2)：2026预印本，train-once/export-many selective spectral hybrid。附录Q说明supplement含实验代码，未核实公开训练权重及稳定仓库；作为最新静态tier参考，暂不伪造运行结果或训练替代架构。
- [ESSSM](https://arxiv.org/abs/2601.22488)：同谱弹性路线，避免与ESSH算成两套独立强基线。
- ReplaySSM官方repo及[作者博客](https://tridao.me/blog/2026/replayssm/)已确认checkpoint+输入日志、输出/写回分离；本项目不能把固定局部重放命名为新算法。
- [RecoverSSM Ascend RFC](https://github.com/vllm-project/vllm-ascend/issues/19733)：2026-10工程提案，投机解码接受状态恢复；是实现线索，不当作同行评审方法或A100基线。
- MatMamba仓库名称已变化；论文§4.2明确GPT-2 tokenizer，不能误用原Mamba2的NeoX token IDs。
- CHASE v2正文明确cache-hole adaptation；本项目不把“漏更会退化”作为新发现。官方代码未确认，保留阻塞。

该检索不证明不存在更接近工作。论文作者报告的数字未充当本项目实验结果。原LITERATURE.md保持历史文本，新增核查记录在本文件。

## 必要统一对照及实现边界

|对照|定义/实现|成本与允许用途|
|---|---|---|
|Full|官方预训练Mamba2始终完整计算|原生fused forward及prefill/step；质量、能力、资源参照|
|Static Narrow|全序列固定head前缀|projection/conv仍完整，SSM gather、out_proj列裁剪；cache/权重常驻完整，非真实显存压缩|
|Random|每层固定随机head集合，seeds0/1/2|mask采样seed并非独立模型训练；配对文档评价|
|Gradient-based|Phase13 grad×weight排序，校准train8文档|校准时间/token数单列，不读取validation/test梯度|
|Anchor-aware|历史anchor先验，其他层更窄，使用相同梯度head顺序|与uniform整数总head数完全匹配；不同层分布不等价相同延迟|
|Freeze|未激活SSM保留旧值|已有机制的单更新接口测试；Conv单列，未开展full→narrow→full研究矩阵|
|Zero|恢复接口显式将缺失SSM置零|只作独立接口测试，不能把持续清零说成优化恢复|
|Decay-only|未激活SSM仅乘transition|alpha和投影等若需要计算必须计价，不能宣称免费|
|Shadow Update|所有SSM继续更新，输出可只读active部分|接口测试。当前参考算完整更新不声称加速；无新选择策略|
|Fixed Replay|完整checkpoint+记录局部hidden，固定重放native step|包括投影、Conv、readout和缓存克隆，实际输入buffer计字节；高成本参考非官方output-only核|
|Full Recompute|从完整历史tokens构造完整模型状态|model_gate检验同输入完整重算；完整计算成本不是部署竞争策略|

已知公式均为标准选择性SSM：`S_t=exp(-exp(A_log)*softplus(dt+dt_bias))*S_(t-1)+softplus(dt+dt_bias)*x*B^T`。x/B/C取官方Conv+SiLU后值，B/C按原group映射。门控、RMSNorm、残差和out_proj另行执行。具体参考文件与来源哈希见 `docs/reuse_manifest.json`、`docs/CODE_AUDIT.md`。`src/known_state_mechanisms.py`只实现已有规则，无风险预测/轨迹偏差算法。

## Phase 2A：环境、正确性与失败记录

硬件A100-SXM4-40GB。Python3.12、系统Torch2.7.0a0+nv25.3/CUDA runtime12.8，driver535.104.12通过容器兼容路径实际CUDA执行；nvidia-smi的CUDA12.2仅驱动标注，不代替运行验收。新项目专属venv，复用系统Torch，不修改原环境。

mamba_ssm2.3.2.post1官方tag commit `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec`；causal-conv1d1.6.0；实际版本/源码哈希由每次provenance和最终环境锁补充。官方Mamba包metadata要求triton>=3.5及tilelang；现有Mamba2路径在3.3.1启动测试，依赖完整性与最终可支持范围需记录，不能以导入成功宣称全包兼容。

失败保留：首次SSH沙箱网络受限后以已授权服务器连接重试；服务器DNS不可用，使用仅回环绑定的临时代理隧道；rsync不可用改tar增量文件同步；旧Triton3.2缺set_allocator；PyArrow26需NumPy2，改兼容PyArrow21；首次TF32严格门禁失败；IEEE复测期间其他项目启动GPU工作，终止自身进程并记录resource_contention，不修改其他任务。

最终数值配置为IEEE FP32 + chunk256 + 进程内 `fp64_cumsum` 原生Triton数值补丁。仅累计及差分FP64，状态/输出和native单步更新未改；不是完全未修改官方kernel。chunk16不足以修复短prefix失败；最终原逐元素阈值及相对L2保持，失败详情见CODE_AUDIT。

测试矩阵：groups1/4、RMSNorm开/关、batch1/2、prefix1/2/3/4/16/128、full/连续/非连续heads、FP32/BF16；逐token4步。测试cache初始化、clone隔离、reset、batch隔离、offset、错误index、污染及固定宽度约束。预设阈值见configs/gate.json；未通过时禁止放宽阈值继续。

模型级门禁独立检查24/48层输出、logits、Conv/SSM最终cache、同步权重+状态重排、权重独改/错cache索引负例，以及同tokens完整重算。Phase18历史53条fail完整保留，当前检查不能外推为历史全部修复。

## Phase 2B：能力与数据协议

Mamba2-130M先做4篇WikiText与16条LAMBADA smoke；只有全宽NLL<log(200)、LAMBADA至少1条正确且格式/指标检查通过才进入既定子集。该门槛只排除明显无能力，不代表完整任务高准确率。记忆召回先做短自然语言4选1能力与错误标签负例；接近随机则降低难度或拒绝作为正式任务，不训练新网络来掩盖模型能力。

WikiText-2 raw按文章一级标题分文档：train校准8篇、validation16篇、初始test可用61篇，固定每篇前257tokens；能力smoke使用的前4篇在正式矩阵前隔离，最终独立test为57篇。文章规范化SHA256与token窗口SHA256跨split查重；不足64篇时保留真实数量，不制造样本。LAMBADA官方OpenAI test前144条长度≤1024样例中前16条隔离作能力smoke，后128条作独立正式子集，不称完整官方分数。原始dataset revision、tokenizer revision和样本指纹随结果保存。

校准/验证/测试不交叠。静态anchor为历史固定先验，未使用test调参。精确文本/Token查重不代表已消除所有近重复，也不能证明预训练语料与benchmark无交叠。Calibration/validation不得因相同文本而被test重新使用。

## Phase 2C/2D：冻结实验矩阵与公平性

configs/benchmark.json事先固定：Mamba2-130M和370M；WikiText57篇×256预测tokens、LAMBADA128条；Full/Static Prefix/Random3seed/Gradient/Anchor。130M 528 vs full576 heads，370M 1440 vs full1536，anchor预算精确匹配；训练权重均冻结。统计以文档/任务样例为单位，2000次配对bootstrap，mask seeds分别报告，均值方差不冒充独立训练seed。

计时batch1，prefill128+decode32，5次warmup、30次正式；CUDA同步wall-clock包含Python派发、cache更新和gather/scatter。记录tokens/s、prefill p50/p95、decode/token、peak allocated/reserved、cache tensor bytes与replay buffer bytes。分配数量/FLOPs单列，不换算为真实加速。候选计时前将参照Full权重移至CPU，避免将评估参照显存计入baseline；稠密cache不会因逻辑mask变小。输入buffer/checkpoint/restore的开销在接口实验另记。

质量：token加权NLL与exp(NLL)、末32个实际预测位置Continuation NLL、KL(full||baseline)、Top1一致率。LAMBADA last-word贪心精确匹配，子词目标以teacher-forced历史计分，多Token词需所有位置正确；不把该指标与自由生成混同。自由生成能力smoke另外保存，不合并主NLL。

正式计时必须无其他GPU任务争用；重编译、失败和中断保留但不纳入吞吐分布。首轮50 GPUh硬上限，实测后控制矩阵，不扩参数搜索。

## 实际结果与阶段判定

正式结果、资源、置信区间与阶段判定见下方自动生成记录及 `results/public/STAGE2_REPORT.md`。

## 第二阶段初次交付（复核前历史记录）

**状态：PARTIAL。** 原生CUDA验收通过；原生两规模两任务2,590条、MatMamba独立官方checkpoint推理1,480条，共4,070条质量结果，独立完整性/有限数值/配对审计通过。所有失败及中断保留。完整指标、30次计时分布、2,000次配对bootstrap区间与资源范围见 [阶段报告](results/public/STAGE2_REPORT.md)、`results/public/native_summary.csv` 与 `results/public/runs/`。

|原生Mamba2固定宽度|130M Wiki PPL / LAMBADA|370M Wiki PPL / LAMBADA|
|---|---|---|
|Full|24.802 / 50.78%|16.808 / 62.50%|
|Static Prefix|37.974 / 22.66%|25.211 / 53.91%|
|Gradient|30.444 / 22.66%|19.642 / 52.34%|
|Anchor|28.917 / 40.62%|19.286 / 47.66%|

Random seed0/1/2均保留，130M PPL分别2969.108/57.424/70.241，370M为25.603/30.834/38.919。极端结果未剔除；精确相同random0 mask的独立dense-state/selected-readout参考与物理裁剪一致，不能据此解释新的State Debt机制。各seed统计和每样例指标见报告，不把PPL算术平均作为汇总质量。

真实decode中所有窄路径均慢于各自Full，完整稠密cache未缩小。130M Full54.18 vs Anchor39.87 tokens/s；370M Full27.47 vs Anchor20.67。计入实际Python派发、gather/scatter及状态更新，未声称GPU加速。

- MatMamba：官方130M/370M、tier1/2/4/8全部通过增量logits门禁；补充逐层Conv/SSM cache及clone隔离16/16。分别740条质量记录，官方checkpoint推理完成，训练未复现；GPT2/FineWeb与NeoX/Pile主表分开。
- ReplaySSM：官方kernel端口4/4正确性通过，warm-cache组件30重复计时完成；batch1该端口慢于native，并有额外54,052/70,692字节输入ring。非vLLM、非原论文端到端性能复现。
- SkipRNN/VCRNN：仅统一Mamba2既有机制接口通过；Freeze/Zero/Decay/Shadow/FixedReplay与FullRecompute无系统性新假设实验。
- CHASE：官方代码/权重未确认，官方训练复现BLOCKED；ESSH/ESSSM仅文献参考。

正确性最终为块级293/293、窄优化复验101/101、原生130M/370M模型门禁各7/7、实际固定窄模型16/16、MatMamba cache16/16、独立FP64参考及Replay4/4。正式使用IEEE+chunk256+fp64_cumsum原生Triton数值补丁；原始官方kernel的严格state验收仍失败，原失败保留，未以放宽阈值放行。具体矩阵及限制见CODE_AUDIT与原始cases。

来源记录有实质缺陷：28份原provenance commit为空且dirty=False无效，因tar所有权导致Git拒绝、旧记录器忽略返回码。原件不改写；独立逐文件SHA256与历史commit精确匹配28份原记录，新增metadata正负回归通过后合计29/29；全部config hash有效。canonical复现commit不证明原HEAD/dirty状态。修复仅新项目所有权、同步--no-same-owner及Git失败立即中止，详见 `results/public/provenance_addendum.json`。该问题计入PARTIAL。

校准/验证/测试及smoke隔离的精确文本/token交叠0；不宣称已消除近重复或预训练污染。记忆选择题只有4个独立模板，不能当32例正式科研基准；尚缺独立大样本记忆召回任务。两尺度BF16正式质量矩阵、跨机器复验、完整训练/serving复现未完成。

原生正式wall1556.66秒、MatMamba789.52秒（含各自运行/JIT范围）；单GPU整个执行窗口保守上界及1668条NVML采样见resource_accounting.json，不把墙钟或采样峰值当精确GPU活跃时长/全阶段峰值。全部运行在50GPU小时试点预算内。

第三阶段仅建议审核IDEAS.md既有H1–H5的预注册固定日程、同轨迹重放与跨层轨迹偏差区分、完整缓存/重放成本；本阶段未实现或执行。当前停止，等待审核，不public push，不进入第三阶段。

## 严格复核与独立记忆基准（2026-12-03）

本轮重新判定以 `results/public/review/PHASE2_REVIEW_REPORT.md` 与 `phase3_entry_verdict.json` 为准；前述PARTIAL保留为初次交付历史，不改写旧原始结果。

- 补丁来源：锁定官方两文件，六函数AST白名单及helper/imports/完整derivation patch通过。原生CUDA独立FP64前向补丁10/10；生产长缓存16/16；算子梯度补丁4/4；真实完整mixer VJP5/5（包含历史层16）且错梯度索引拒绝。forward阈值未放宽；梯度负prefix未检出如实保留。新Wiki train8校准的完整排序和retained masks与历史完全一致。
- 记忆基准：自建单查询自然语言关联召回，非官方MQAR模型/训练复现。Calibration32族、Validation512族、Test1024族，每族两个反事实变体；在Validation选定四事实128/256两个长度后冻结Test。两模型×七策略×2048变体，共28,672条质量记录。跨split实体、样本族与完整token交叠0；独立文本oracle和错误metadata负例通过。预训练污染及模板/基础词重用限制保留。
- Test总体四标签准确率为Full130M54.44%、370M67.14%，分层族bootstrap95%CI分别[52.00%,56.74%]、[64.65%,69.53%]；两个长度均独立通过Full能力门槛。Static39.06%/63.87%，Gradient37.21%/55.71%，Anchor34.72%/43.90%；随机三mask全部报告。Anchor在此任务不优，不按Test改排序、难度或策略；不解释为新的State Debt发现。不受限next-token准确率另报，不能将四标签分数当自由生成分数。
- 所有窄策略在各自模型内匹配head总预算；130M/370M保留比例91.67%/93.75%不同，不声称等裁剪比例规模泛化。主结果按长度保存，策略与Full按样本族配对；变体和mask seeds不冒充独立训练样本。
- 新来源：prospective schema2绑定实际Git、关键源码/configs、实际库及conv二进制、全部消费数据、权重/tokenizer SHA、命令和seal。14项完整运行独立核验通过。旧28份HEAD/dirty不回填，29份只属源码归属；旧model-review环境profile误标保留，原始实际bindings证明补丁路径。CPU审计器来源独立记录。
- 成本：召回v1/v2共八次尝试合计wall2,444.89s、已结束资源等待间隔4,179.92s；六次资源中断/启动失败全部保留，未完整计时等待不补估算。最后成功尝试的最大PyTorch allocated峰值130M802,421,760bytes、370M1,811,009,536bytes，非全阶段NVML峰值。其他任务出现只停止自身、等待同一GPU；无GPU加速或精确活跃计费主张。

准入硬条件、条件性缺项及后续动态契约/训练/端到端性能验收见 `docs/PHASE3_ENTRY_CRITERIA.md`。本轮只完成第二阶段复核，未运行H1–H5、未实现State Debt新方法、未push；本机/服务器同步与最终安全状态以交付检查为准。
