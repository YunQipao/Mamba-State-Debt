# Phase 3A 失败、反例与适用边界

## 数值与空间对照

A0 20/20 使用已有 atol=.002、rtol=.0002、relative L2≤2e-5。两尺度在 100% 宽度、零长度缩宽、固定窄宽和同输入 replay 对照中的观测最大相对 L2 为零。错误索引、错误状态和遗漏卷积历史被检测。人为损坏卷积历史也改变了恢复后 logits。该范围为 A100、FP32、batch1 和现有架构，两种原组归一化顺序另有独立 PyTorch 用例。

H1 pilot 的 100% 对照 ΔNLL 为零，完整历史重算产生约 1e-6 nats/token 的数值差。H2 pilot 的完整 F 状态替换在测试续写上等于 Full。只缩最后一层时，同输入局部恢复的 W8 ΔNLL 为零。只缩第一层时，第一层 L−F 为零，下游可以存在明显差异。

H2 pilot 两条全层条件中，缺失 head 恢复与所有 head 恢复的质量相同。这与活跃 head 已沿实际窄输入正确更新、所有卷积历史持续更新的设计一致。Conv 单独恢复到 L 时，实际与 L 的 Conv 已相同，因此这项是预期的语义对照。它不覆盖停更卷积或不同卷积来源的机制。

## 输入与执行记录

- 首次隔离 CPU 数据准备的本地默认分支和共享路径尚未建立。修正后才生成数据。第一次没有写入任何样本或模型预测。
- 确认前的输入长度审查发现 10 条空查询比对应主查询长。按两者较长长度分配 cache capacity，保持两套 token 序列与评分完全相同。探索集中无此长度差异。
- 服务器权限自动审核曾对一次只读监测超时。重试成功，实验未因此重启。所有实际运行、日志、数据和封存文件在 results/phase3a 下。
- 参考提交没有独立 BENCHMARKS.md 和 VALIDATION.md。实际继承 BASELINES.md、复核报告、召回协议、两模型原生测试和来源记录。

## 推论边界

- 两尺度是同一架构的两个权重规模。约 83% width 按整数 head 实现，130M 为 20/24，370M 为 27/32。
- 定量确认只在预定主要宽度、32-token gap 与静态策略下进行。更长 gap、不同层和更窄宽度的探索样本很少。样本族 bootstrap 的统计单位不是变体或策略行。
- 自然文档及实体键通过精确隔离，预训练接触与近重复仍未知。合成关联召回只涉及四个颜色与单查询，从这一任务不能推断一般长期记忆。
- GPU 计时覆盖 Python、cache clone、原生递归、oracle 和数据汇总，不能用来宣称设备端加速。阶段保留稠密状态，局部 Oracle 的额外记录和内存已计量。

## 确认运行与科学反例

- 原串行控制器在 130M 封存后只创建了 370M 队列目录，未见任何预测、启动事件或存活队列。原因未确证。验证无自身 GPU 任务和同名输出后，370M 用同一冻结提交和配置单独启动。无已完成样例重算。其首条样例约 297.23 s，含首次 Triton 编译，热运行约 22 s。
- 四次实际 GPU 队列子进程均正常封存，未观测到资源争用退出。默认 macOS 绘图后端在沙盒退出；切换无界面 Agg 后重绘成功。图形修复未修改实验结果。
- H1 主区间同时包含有意义的正、负效应。H1 不能用 Freeze−Full 的总质量下降或单尺度召回结果替代。H2 在主 Gradient/32-token gap 条件成立，Random 和 Anchor 的各 8 篇敏感性区间跨零，限制掩码泛化；长窗口效应弱于早期窗口。

## Phase 3B-0

- 扩展 WikiText 独立文档前，CPU 数据准备的第一次尝试因复用召回验证分支缺少 `Path` 导入而退出。该失败发生在写入新数据和推理前。保留 `data-v2-failed-import` 与 `cost-pilot-launch.log`，修正后使用独立输出目录，旧召回分区逐字节一致。
- 一次本地汇总先于 370M 成本 pilot 完成，因缺少完整输入而停止。保留当时的空输出目录并用独立目录重试。下载尝试只读取带 seal 的结果，尚未封存的结果未作为观察值。Mac 默认字节码目录的写入权限检查失败后，用工作区缓存重做，源码语法检查通过。
- 130M 探索集 83%/128 的 H2 均值为负，独立确认在两尺度为正。小规模探索的方向不稳定，确认矩阵保留了该条件。H1 在主条件有正平均差，但校正区间覆盖 +0.02，67%/128 的 130M 平均差为负。均值和少量 Oracle 反例不改变事先冻结的判定规则。
- Gradient 有独立确认。Anchor、Random、92% 与 512-token gap 仍限于探索或诊断。WikiText 跨阶段按文档哈希与精确 token 前缀隔离，召回按实体键与样本族分离。四选短词名召回、WikiText 与两种同架构规模的结果均保留任务边界。
- 4 篇探索文档的 H2 W8 均值表明，92%/128 的 130M 约为 −0.002，83%/512 的 370M 约为 −0.068。130M 仅缩尾层的 H2 在数值精度内为零。这些边界不支持“所有宽度、间隔、层或文档均存在实际轨迹损失”的结论。
- 分块重算与逐步 replay 的性能比较使用已知历史 token 或已记录 hidden，实时 Decode 仍逐步更新。连续前缀端到端实验仍会进行索引。受污染 checkpoint 上的后缀重放以及单组局部回放都没有完整轨迹精确性。完整状态替换是 Oracle。
- 正式队列正常结束后，第一次补充诊断的 SSH 交接已完成 Git 快进，但未创建执行目录。核对没有同名 writer 后，仅启动待跑队列。补充逐时刻诊断的首次 130M 尝试把跨进程派生标量的逐位相等作为边界检查，首条探索文档退出。保留原 provenance 与错误日志。v2 在新的输出目录做同输入原生 CUDA Conv/SSM 张量对照，严格沿用原 A0 容差，并另外保存派生标量与旧诊断的差，避免两种检查混淆。确认数据、正式成本记录与冻结协议均未改变。
- v2 的派生描述量与旧边界对比中，两尺度的最大跨层相对 L2 标量差分别为 2.18e-7、3.54e-7。130M 中最大余弦变动约 0.033，发生在局部相对 L2 约 2.38e-7 的 Conv 层。原生张量对照的最大相对 L2 分别为 1.66e-6 和 2.09e-6，低于原 2e-5 上限，两模型对照均通过。该复核没有引入新的数值补丁。

## Phase 3B-0R

- 两模型原 CUDA 门禁通过。错误 head 索引和遗漏 Conv 历史均触发失败，保留验收数值。真实模型为共享 B/C 单组，新增双组对照限定等额保留原组的合成用例。
- Nsight Compute 首次硬件流量采样在约 353 秒后仍无结果，观察到宿主 worker 用满单核且 GPU 利用率为 0%。原因未确定。只终止本项目采样进程组，完整保留空输出、进程诊断和队列退出记录，按 TIMEOUT 封存。采集器补加了限时和自有进程组清理，并通过无 GPU 的成功/超时子进程控制。未将代码修复当作硬件采样成功。
- 130M 独立静态模型常驻权重较小，实测峰值却从 546.57 MiB 升至 624.48 MiB。370M 的峰值由 1535.14 MiB 降至 1440.26 MiB。两模型独立静态的 W8 ΔNLL 超过 0.60，较短延迟不能按等质量收益计。动态紧凑缓存还需与完整 checkpoint 共存。
- 130M 主配置的四篇探索文档上，精确局部重放的平均 W8 ΔNLL 为 −0.02349，370M 为 +0.08691。保持该有限样本的反例，原 3B-0 的独立 H2 判定不变。
- 短 gap 的恢复成本吞掉多数节省。长 gap 虽明显快于 Native Full，两个模型相对等优化全宽的中位数仍为负。辅助测量跨相邻排队进程，保留与频率漂移相关的限制。

## Phase 4R — 2026-12-04

- 首轮 `allocation_pilot.py` 只把 src 加入模块搜索路径，导入 scripts 中的已审核 setup/load 失败；20.817秒队列墙钟、没有模型预测。失败日志保留。提交 `029d553` 显式加入 scripts，沿用原数值补丁与容差，未修改模型算法。传递增量 bundle 首次以 main 读取失败，因为 bundle 声明 HEAD；随后用 HEAD 完成快进，没有覆盖数据。
- 本机首次 py_compile 命中受限的系统缓存目录；设置临时 PYTHONPYCACHEPREFIX 后编译通过。与 CUDA 数值无关。
- 存储路径检查发现项目目录位于 DPC 文件系统，不能宣称私有 checkpoint.pt 的读取就是本地冷 SSD 测量。原脚本字段 `ssd_load` 保留，解释为 warmed project-file load；本阶段没有验证冷 SSD 或完整 serving P95。协议中 SSD 条目属于未完整实现的范围，不用估计补成实测。
- Phase4R 的探索/内部验证来自已看过的旧文档，不作为新的独立确认。分配计时每文档单次、顺序未随机化，不支持亚百分比加速结论；prefill 范数代理的 hook/同步成本没有独立计时，不能认为免费。Full 与 Oracle 副本用于诊断，诊断进程峰值不能当作部署峰值。
- 在任何存储试跑开始前发现初稿仅汇总W32且漏记量化编码/文件写入成本，提交 `9f2cacf` 增补W8、原权重/额外tier字节及编码账本。没有改变A/B源码、输入、判据或数值补丁；A/B仍绑定 `029d553`，存储运行绑定新的实际执行commit。


## 2026-12-04 Phase3C失败、反例与未解决问题

- 48个静态条件中16个BF16窄条件被原门限拒绝，完整失败记录保存。未修改容限或新增数值补丁；32个其余条件通过不能覆盖这些失败。
- 两模型50%动态缩宽首篇gap ΔNLL约3.545/2.989；Full重算只消除恢复后状态误差，不能修复gap输出。高速度配置不具备已证明的质量约束。
- 370M受保护前缀的suffix实验在8篇旧文档上，自然恢复W8均值略优于Full；精确恢复不是普遍质量增益。边界记录一次配对计时出现负差，视为噪声而非收益。
- 同实际token重算通过，但生成字符串不会回到一直Full的分叉前轨迹。自由生成自然/精确分支共享首个参考next token，结论严格限定该条件。
- 首次batch16 prefill编译约292.5/286.7秒，排除热结果但纳入队列资源。370M重算五次有一次慢于Full，未报告稳定请求加速。
- 新数据均为旧探索输入；没有新增独立确认、780M/1.3B、batch64、正式接受率、生产serving或跨设备证据。Random仅一套固定映射。
- 本机编译检查首次命中系统Python缓存写权限，改用显式临时pycache后通过；服务器无rsync，使用tar/scp追加同步。Git公开工作副本缺作者配置，设为已有Codex身份后完成本地提交。一次GitHub目录树请求传输失败，改为锁定commit读取特定官方文件。
- 更宽泛的公开路径预扫描命中了既有历史来源文档的公共旧路径，不是新服务器凭据；保持历史不重写，以确切本项目私有目录与密钥/令牌/内网规则重新检查。初次失败审计保留在私有收尾记录，不隐去。

## 2026-12-04 Phase3D失败与边界

- gate-v1工厂误认Block/Mixer；v2将last-only logits与全序列比较；v3原生Conv的12/20-head channel-last stride不合法。独立修复并保留partial，Conv只换等值布局。
- gate-v4随机adjoint元素级失败未通过改阈值处理。v5只对真实LM局部激活/adjoint取得独立FP64资格，不保证任意随机梯度。
- functional-gate-v1全模型跨三块LoRA梯度94/96失败，最大relative-L2约0.001971。单块约6.3e-7通过，固定同输出adjoint仍有跨块失败；首/尾层固定局部输入/adjoint的FP64三块VJP又约1e-6通过。根因未定，不能直接说官方initial-state backward有错。D2入口保持拒绝，未训练新损失，D3不在该路径训练。
- 83% KD validation ΔNLL约0.015，独立test0.10414、同时区间上界0.13830，未建立0.1等效。未根据test追加83% LM、改rank/LR或延长。有限预算不证明更多训练也不可能成功。
- 召回Full50/64、83% KD17/64。官方MatMamba Full/50%各32/64是边界，不把LoRA失败外推全部嵌套模型；该追加也非新的独立确认。
- BF16旧输入第3/4步logits相对误差约0.00222/0.01250。连续化update参数的4步控制通过，只定位布局/Kernel分支，未放行BF16主性能。
- performance-v1含诊断Tensor，峰值不宜作部署结论，主动停止并保留partial。v2移除诊断驻留；顺序Graph池仍影响峰值，补5独立进程。Eager测量有Graph驻留，峰值不等于无Graph Eager；不能线性外推并发。
- 无370M训练、手机/Metal、长期Agent、混合宽度serving、量化Full或同体量独立模型完整比较。6次非零退出计入资源，不将缺项填成实测。本机py_compile触及系统缓存权限，改用无写入AST检查；文档追加脚本stdin编码失败后改直接补丁，均无实验数据改动。

## Phase3E 补充（2026-12-06）

保留results/phase3e/failure-ledger-v2，v1不覆盖。包括data-v1样本库存不足、training-data-v1误把Token计数当序列、discovery-v1 Random1数值拒绝、bf16-v1 batch接口错误、Mac CPU回执缺transformers、analysis-v1统计索引冲突。后者已加task键并通过5项回归；所有修复不更换确认数据、门槛或已完成预测。最早null仅一族的设计不足在确认前补全部16探索族，不事后改任务。

科学负例：MemoryAnchor语言严重恶化；严格反转0/2未过；普通记忆混合后新结构主召回无增量；所有Head窄模型未达到Full语言/记忆联合质量；查询读出高分不意味着本层SSM储存重要。新PTB训练与旧WikiText域不同，语言失败不证明容量绝对不足。

工程未解决：BF16四个窄配置长轨迹失败，完整24层跨块96项梯度94项失败依旧。浅层通过不代替完整门禁。新共享布局无投影权重副本，但窄视图算子拆分更慢，动态缓存仍双buffer。正式性能前发现Graph缓存指针失效入口，改为copy至捕获缓存后重新通过整个请求门禁才计时；未使用错误路径结果。旧审计程序逐文件fork慢，两个CPU审计结果最终均完整PASS，未更改核验标准。

证据完整性PASS仅表示原文件、原提交和SHA相符，不将科学失败、数值失败或无原provenance的取证记录转为实验成功。动态训练继续BLOCKED，阶段停在3E，未push。

## Phase 3F — failures retained, 2026-12-07

- 原causal-v1完成11配对后数值门禁失败，原始partial不补seal；续跑只处理未完成配对。独立探针显示Native prefix-step也可能超阈值。causal-v2最终颜色8、数字5有效，数字11/13/15三族拒绝，不解释为新记忆效应。
- trained-storage原探针缺corrupt no-op补验。新增64路径中62通过，joint/color/family0与train-C/digit/family0整对剔除；各模型有效族不完全一致，不将未配对均值差认定训练改变路径。
- multi-axis-v1在init前导入错误（E/F同名quality遮蔽）退出，没有伪造原provenance；修复stage-first导入。v2非标准State122形状PTXAS冷编译预算停止，只终止本项目已验证PID/进程组；v3继承5个已完成配置，追加3个未运行配置。122/116/30混合形状NOT_RUN，非质量失败也非成功。
- Shared20对Native门禁relativeL2=2.000865e-5失败，不放宽2e-5，不计时。新的hot/packed/native对照均独立通过整请求/cache门禁，不能填补shared20空缺。
- BF16+FP32 decode-state控制前两版被缓存dtype/错误prefill验证器拒绝；仅接口控制修复，不改数学或阈值。v3 Full B1/B16通过，83% B1/B16均失败；原BF16窄4/4失败仍保留，无BF16主性能。
- 原24层257输入跨块94/96失败保留。新原条件固定adjoint全链FP64：Native2/96、单块2/96、三块65/96通过；原生不是全链真值。另以同一实际输入/adjoint逐层FP64比较24层120/120局部通过，只定位边界，不覆盖全链失败或授权动态训练。
- 两次CPU report直接运行出现UTF8源码识别错误，字节解码/compile独立通过；一次stdin解释修改也在执行前被拒绝。显式UTF8 cookie后报告成功。失败post-hoc取证存report-render-failures.json，不重跑模型或统计。

37个原provenance目录：32个原始seal完整PASS、5个partial仅来源/完整性核验；早期import的driver traceback另存forensic ledger，不伪造原始身份。CPU5项统计正负检查通过。来源完整性PASS不代表数值、质量或科学主张PASS。没有隐去语言/记忆未达标或D−C校正区间跨0的结果。

## Phase 3G — 2026-12-07

Retain data-v1 empty-helper failure, validation-v1 tuple-assignment failure, pre-delta dynamic-pilot Path/tuple failure, completed Joint-LM seed1 merge rejection, and source-guard initialization failure with no provenance/model execution. Only missing controls/unrun training were continued, without overwriting originals or retraining completed checkpoints. A companion reproduces the merge rejection at unchanged tolerance.

Strict integrity-v1 FAIL is retained; exhaustive follow-up identifies two non-runtime analysis/report files from another committed revision in one Gradient-LM seed1 snapshot. The original run is SOURCE_QUARANTINED and excluded from final scientific aggregates. integrity-v4 covers44 records:38 strict PASS,4 partial integrity-only,1 no-provenance forensic-only,1 quarantined. Earlier failed/subset audits are retained too. No provenance was retroactively repaired. Future research-source/HEAD checks and an operator rule prohibit syncing a live checkout.

Digit dynamic pilot rejects3/8 Native no-ops and stops; direction confirmation retains89/128 complete paired families and is BLOCKED. Color111/128 is conditional on numerical acceptance. Scalar-transition exact local projection does not imply Full counterfactual trajectory; absence of a practical NLP loss does not imply no lost memory. New causal controls support recoverable facts but not universal storage/transmission/readout roles. All BF16/full-chain gradient historical failures remain unresolved and were not rerun.

## Phase 3H — retained failures and boundaries (2026-12-07)

- 初始results整体软链接与tracked results/public冲突，旧私有排除数据未进入首批CPU生成；该初始化无效，原目录保留为initial-layout-*，不用于确认。改为每个私有phase单独软链接，新data-v2独立排除/解析/源Token回放PASS。Git bundle按main读取的初次失败无实验结果，后续读取其实际HEAD。
- 130M校准文档的Full分段no-op在原逐元素allclose失败（relativeL2虽小），14/15集合保留唯一失败；不放宽原.002/.0002/2e-5阈值。静态要求对应整段Native/紧凑布局门禁，动态仍每个输入独立检查。主自然130M800/800、370M240/240通过不能改写该校准失败。
- static-pilot-v1错误将不适用的分段校准失败作为静态全局前置，在预测前停止；v2因queue.py遮蔽标准库，在Torch导入前失败。分别保留原provenance/日志；新冻结checkout修正接口/文件名，不修改运行中的源码。
- 非均匀原生scan冷ptxas编译在static-pilot-v3未完成候选中耗时，451.655秒主动终止自己的worker；已完成216行候选不重跑，未补造原completion seal，另取证ledger。剩余候选v4使用新逐层紧凑持久缓存＋128维scan临时workspace，不能宣称scan计算也已缩减。
- 正式主控制器在前三项完成后未继续，其SSH/控制器中止根因不明。原结果与事件留存；确认GPU空闲后，同一个冻结checkout/job清单恢复，跳过已有seal。handoff receipt单列空档，不把它伪装为GPU计算或外部任务等待。
- 历史方向prefix在pilot即因完整族不足阻塞；方向gap确认46/64不足75%而BLOCKED。其他通过数量门槛但有拒绝的颜色/数字/方向单元仅在接受样本条件下解释，不静默删除失败族、不回收校正名额。
- 次要2/8事实输入的null_tokens辅助字段继承父4事实值，但history.py不使用该字段；独立audit验证真实tokens/target/位置/标签交换，192条原输入均不改。不能据此报告null对照或无条件能力。
- Mac系统Python无Torch，依赖完整实验环境的CPU统计测试在导入前退出；不改变系统环境，原Linux环境6项CPU统计/导入检查PASS。此工具调用失败不是CUDA或模型质量失败。
- 性能协议原“host token copies included”描述与实际GPU-resident输入不同；在首个H性能输出前追加勘误。实际计时包括Python控制、设备缓冲复制及同步prefill/decode，不含分词、H2D、网络和服务调度。不修改原冻结计时代码，不冒充完整服务请求成本。
- 所有既有G来源隔离、BF16窄、完整24层跨块梯度失败继续保留。H未加载隔离训练权重、未修改数值补丁或以浅层通过替代旧完整门禁。Full状态Oracle和局部历史输入日志均是收费诊断信息，不等同可部署恢复器。
- 报告期成本复核发现history.py通用row中的partial32_zero_start.local_input_bytes=0未表达它实际需要最近35个Token逐层输入（32重放＋3 Conv warmup），gap_writes_only_oracle的0辅助字段也不能代表零成本。原字段不改，history-costs-v2独立派生最低2,580,480字节partial输入需求；实际诊断仍持有全gap trace，峰值含全部Oracle。Oracle依赖完整局部checkpoint/输入/前缀互补信息，不作为可部署低成本策略。此问题影响原始row的成本解释，不改变已封存预测或主统计。

- 已封存path-memory之后的CPU聚合首次在导入前失败：继承helper改变sys.path使通用模块名analyze指向Phase3D，没有boot符号，未创建分析目录/未产生统计。新CPU checkout改为按明确H文件路径加载同一冻结统计公式；GPU源码、预测、门槛和原始seal不变。
- 性能首个Native batch1 v1在prefill后、首个数值比较前因assert_close未显式导入而NameError，未产生有效计时或门禁PASS；队列停止。原provenance/日志保留。修复为显式导入既有runtime.assert_close，容限和计时算法不变；新输出v2、独立冻结checkout及CPU导入检查，不能覆盖v1或将其记为成功。

## Phase 3I — retain negative, unsupported and unavailable evidence (2026-12-08)

- Primary practical-effect gates failed despite mean gap-NLL matching; this is statistical/scientific non-support, not a numeric reject. The quality-only point is outside.02 but its corrected interval is not; it must not be relabeled successful. D/gain has no common support. No replacement doses/documents.
- Mechanistic ridge fails the strongest-reference frozen increment; do not remove the configuration-mean reference or reinterpret<5% State gain as success.370M and full memory Confirmation stopped prospectively under these decisions.
- Four-fact shipping Full4/16 is ability-blocked; preserve all inputs. Independent pre-frozen two-fact generation is a different task, not a replacement confirmation. Original directions/BF16/full cross-block-gradient failures remain unchanged and were not rerun.
- Discovery128-label gap window contained one boundary target; separate internal127-only audit before matching preserves old files, fixes selection window and retains all CUDA costs. See research/phase3i/GAP_WINDOW_AUDIT.md.
- One CPU-only secondary v1 derivation carries an uncommitted-source hash; retained unused. v2 after source commit is selected; raw predictions/gates unchanged. Source audit explicitly distinguishes these derivations. Mac FPU warnings were checked by independent Linux fits/statistics, not suppressed to obtain a scientific pass.
- Residual Streams paper's potentially newer OpenReview revision could not be independently obtained (official verification/API403). arXiv v1 reviewed, latest coverage uncertain. No novelty assertion based on third-party mirror or absence from search.
- No GPU-worker nonzero exit, numerical reject, contention or timeout in this stage. This does not turn failed scientific/ability gates into completion claims.
