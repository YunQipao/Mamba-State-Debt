# -*- coding: utf-8 -*-
"""Render F tables from immutable derived analysis; interpretations reviewed separately."""
import json,math
from pathlib import Path
HERE=Path(__file__).parent;ROOT=HERE.parents[1];RAW=ROOT/'results/phase3f';r=json.loads((HERE/'analysis.json').read_text());q=r['confirmation'];integrity=json.loads((RAW/'integrity-v1.json').read_text());assert integrity['status']=='PASS'
def save(name,ls):(HERE/name).write_text('\n'.join(ls)+'\n')
def ci(x,scale=1):return f"{x['mean']*scale:.4f} [{x['ci'][0]*scale:.4f}, {x['ci'][1]*scale:.4f}]"
def pct(x):return f'{100*x:.2f}%'
names=['full','gradient','joint','anchor','train-A-gradient-lm','train-B-joint-lm','train-C-gradient-memory','train-D-joint-memory','train-anchor-lm','train-anchor-memory','train-gradient-staged','train-full-lm','train-full-memory'];names=[n for n in names if n in q]
ls=['# Phase3F 语言与记忆质量闭环','','2026-12-07；130M、FP32、一个训练seed。WikiText103首train分片内64篇新文档级留出（不是官方test PPL），128个新召回族，每族交换两变体、颜色/数字两任务；主要干扰128。两任务共享样本族，不能说有256个独立族。三个延迟/二次查询不是更多独立样本。','',
'## 训练域及评价混杂审计','','D为WikiText2 raw，E为经过处理的PTB，含<unk>/标点与新闻域差异；教师是同一原始Full权重。D有grad clip1和.1cosine LR floor，E没有clip且endpoint0，D验证256而E验证短文章256＋查询复合选择。F选WikiText103 raw新文章，保留E优化器/损失/预算，验证512且只按语言选checkpoint。因此F修复了同域训练来源，却不是只改变语料的单变量D复现，不能宣称域差异是唯一原因或纯容量硬限制。','',
'## 独立确认结果','','|模型|自然NLL|ΔNLL对原Full同时界|颜色/256|数字/256|LAMBADA/64|语言＋两记忆门禁|','|---|---:|---|---:|---:|---:|---|']
for n in names:
 x=q[n];ls.append(f"|{n}|{x['nll']['mean']:.5f}|{ci(x['delta_nll_full'])}|{x['memory']['color']['128']['correct']}|{x['memory']['digit']['128']['correct']}|{x.get('lambada',{}).get('correct','—')}|{x['usable']}|")
ls += ['', '可用性不是看均值：Bonferroni预留20模型×3指标的单侧同时界；NLL上界≤.1，颜色/数字准确率差下界均≥−.05。仅Full或Full适配通过不等于压缩模型通过。相对于同预算Full适配的质量仍须另看，不能只选较弱原Full隐藏Full训练收益。','',
'|训练|自然预测Token|记忆预测Token|可训练参数|最佳步|实际训练＋验证秒|峰值allocated GiB|','|---|---:|---:|---:|---:|---:|---:|']
for n,v in r.get('training',{}).items():ls.append(f"|{n}|{v['natural_prediction_tokens']}|{v['memory_prediction_tokens']}|{v['trainable_parameters']}|{v['best_step']}|{v['seconds']:.2f}|{v['peak_allocated_bytes']/2**30:.3f}|")
ls += ['', '各训练262144预测Token，rank8/alpha16，256updates、batch4；Full可训练参数更多，不伪称同参数量。混合按样本50%颜色：样本损失.5全位置+.5末答案，每位置.5CE+.5Full KL，T1。阶段法128步语言＋128步混合，768自然窗口无重复；训练实际访问ID保留。数字没有参与训练，query2为给定正确首答案后的次要任务，不是自由生成。','',
'数据独立解析及所有742个WikiText2文章标题审计通过，352新文章没有同标题重叠；历史规范化文章/key/input精确交集0。候选来自首分片按固定顺序得到的前800篇合格文章再随机分配，不是全语料均匀抽样。未证明近重复、词汇模板或预训练污染为0。新memory-calibration未用于重新拟合排序，固定继承旧排序；访问模板的校准池不冒充严格模板外新排序训练。']
save('QUALITY_CLOSURE.md',ls)
ls=['# 结构保护与普通训练的替代边界','','主要效应只按冻结A/B/C/D检验，不根据确认重选Joint/Memory、门槛、预算、LR或延长训练。历史Anchor LM与同预算Anchor混合是强控制，普通任务混合、KD、LoRA和阶段训练均不是新算法。','',
'|预设比较|语言ΔNLL校正区间|颜色准确率差pp|数字准确率差pp|颜色/数字相对收益门槛|','|---|---|---|---|---|']
for x in r['comparisons']:ls.append(f"|{x['candidate']}−{x['reference']}|{ci(x['nll_delta'])}|{ci(x['color_accuracy_delta'],100)}|{ci(x['digit_accuracy_delta'],100)}|{x['color_gain_pass']} / {x['digit_gain_pass']}|")
ls += ['', '9比较Bonferroni、10000次配对bootstrap，文档/族为单位，seed1072031。未显著不证明等效；同一个seed不覆盖训练随机方差。相对C的收益不自动证明优于Anchor混合或状态轴强基线。','',
'## 本轮判定', '', 'B−A在相同语言训练下，颜色+24.22pp（校正区间+11.33到+36.72），数字+32.81pp（+22.27到+43.36），语言差+.00629（−.01812到+.02845）。说明结构保护在该低预算LM条件下有独立作用，但普通记忆混合C仍是必要强基线。', '', 'D−C数字均值+11.33pp，但校正区间−.39到+23.05，未通过预定正下界；颜色+1.95pp也未过5pp门槛。D语言比C改善.03389 nats，却仍比原Full差约.1604。不能将这一seed的均值趋势认定为新结构算法超越普通混合训练。C−A记忆提高的同时语言上界超过.1相对门槛，属于质量取舍，非所有功能同时修复。', '', 'Gradient阶段法平均ΔNLL约.094接近语言目标，但数字123/256，未达共同质量门禁；Anchor LM语言优于原Full但颜色74/256、数字63/256，说明语言修复不自动等于功能修复。Full混合控制语言NLL2.74935、颜色256/256、数字248/256，优于所有压缩模型；不能忽略可训练参数更多的这个强控制而宣称总体容量已经充分。', '', '这些结果支持有条件的结构×训练互补研究，不支持普通rank-sum排序/任务混合作为已成立新方法；替代关系不是严格等效证明。', '', '## 跨任务与距离边界','','|模型|颜色32/128/512|数字32/128/512|颜色第二查询128|数字第二查询128|','|---|---|---|---|---|']
for n in names:
 x=q[n];cell=lambda t:'/'.join(str(x['memory'][t][str(d)]['correct']) for d in (32,128,512));second=lambda t:str(x['memory'][t].get('query2-128',{}).get('correct','—'));ls.append(f"|{n}|{cell('color')}|{cell('digit')}|{second('color')}|{second('digit')}|")
ls += ['', '每个条件分母256，但统计单位仍128族；这些次要条件仅描述性，不能通过挑延迟替换主任务。LAMBADA64题同样是小样本次要证据；不据单个次要分数推翻主检验。颜色和数字虽然目标不同，仍共享简单四事实关联模板，不能扩大为普遍长期记忆。','',
'## 官方训练架构参考','','|任务|干扰|MatMamba Full正确/256|MatMamba50%正确/256|','|---|---:|---:|---:|']
for task,ds in r.get('matmamba',{}).items():
 for d,v in ds.items():ls.append(f"|{task}|{d}|{v['1']['correct']}|{v['2']['correct']}|")
ls += ['', '原始matmamba-v1的scope字符串沿用模板误写Phase3E；实际读取的明确路径、输入SHA、provenance依赖与冻结族均为Phase3F，原记录保留，不重写历史metadata。', '', '官方权重采用相同提示/答案字符串、自身tokenizer，原生已验收路径；预训练、结构和Head维度不同，不比较原始跨tokenizer NLL或声称同训练预算。完整均值、概率、方差及区间保留analysis.json。']
save('STRUCTURE_TRAINING_BOUNDARY.md',ls)
ls=['# 储存、传递与读出：受控但有限的因果诊断','','全部Clean/Corrupted交换事实、固定强度1。Full反事实donor只作离线Oracle，不进入可部署排序。SSM、Conv、post-norm Head输出、残差对象严格区分。SSM2Heads替换16384值，Head输出替换128值；不将不同对象的绝对效应直接当同预算排名。','',
'## 数值门禁与失败','','causal-v1保留11个完整有效配对后的失败；数字family11在block/no-op对Native完整路径relativeL2约3.53e-5，超过原2e-5。精确输入追加探针显示Native prefix+step也有超阈值条件，不能单独断言block实现错。原始失败和全部layer/cache误差均保留，未改阈值、未用历史重算冒充Native验收。','',f"causal-v2继承已完成有效记录并只处理未完成输入；先检验两个边界no-op/clean全状态正例，再做干预。实际有效配对：{r.get('causal_acceptance',{}).get('valid_pairs_by_task',{})}，拒绝数{len(r.get('causal_acceptance',{}).get('rejections',[]))}。区间是条件于通过数值门禁的探索区间，不是完整随机样本的正式因果确认。",'',
'## 查询前状态与查询读出','','|任务|层|组|干预对象/位置|目标概率提升描述性区间|','|---|---:|---|---|---|']
for x in r.get('causal',[]):
 if (x['role']=='storage' and x['component']=='ssm' and x['boundary']=='prequery') or x['role']=='readout':ls.append(f"|{x['task']}|{x['layer']}|{x['group']}|{x['component']}/{x['boundary']}|{ci(x['probability_gain'])}|")
ls += ['', '所有facts-end、Conv、联合、其他族状态、无效时刻、残差较大预算Oracle保留原始数据。不将“本层状态作用低”解释为“该Head无历史作用”：它可能此前已经把事实传到下游状态。完整恢复正例不等于可部署恢复算法。严格E有限删除反转0/2仍保留，不能用换成patching后分数不同声称通过原假设。','',
'## 训练后的状态依赖','','仅4探索族/任务，同一原始坐标交集中的2Heads，比较Gradient/Joint在混合训练前后。局部索引明确映射至原Head，不因裁剪后索引重新命名。probability gain受基线能力/饱和度影响，变化本身不证明训练将信息因果迁移到另一条路径。','',
'原训练后probe检查了clean正例但缺corrupt no-op，因此追加独立companion gate：同32配对的clean/corrupt各一路，对比Native whole与prefix-step末查询logits及全部cache。两条均通过才进入下表，原效应记录不重跑、不删改；补验结果：'+str(r.get('trained_storage_acceptance',{})), '', '|模型|任务|层|有效族|SSM donor替换概率提升区间|','|---|---|---:|---:|---|']
for x in r.get('trained_storage',[]):
 if x['component']=='ssm':ls.append(f"|{x['model']}|{x['task']}|{x['layer']}|{x['gain']['units']}|{ci(x['gain'])}|")
ls += ['', 'target-write-v1额外在真正目标答案value Token与facts前无效Token作同2Heads读出替换，并提供同实现范数的随机方向。不同模型若被数值门禁拒绝不同族，则表格不是完全配对训练前后效应，不能以均值差证明路径迁移。它不同于all-facts-end位置，不能混称实际写入gate。原始目标位置由序列中唯一目标label解析，不猜测旧offset。','',
'三种干预定义可清楚区分，尚未得到跨任务、跨模型稳定的储存/传递/读出因果分工。选定2Heads的SSM donor影响多数很小，不能证明它们没有储存事实：冗余/分布式编码、时间窗口与干预覆盖不足都是未排除解释。查询Head输出替换和残差Oracle并非相同对象/预算，不能凭二者差值证明角色反转。继承E的严格反转0/2失败仍不被本探索覆盖。', '', '创新风险：COLM2024 Romba、Residual Streams Read/Recurrent States Remember、Input-driven state audit已覆盖因果追踪及不同carrier功能。当前小样本/数值拒绝的证据不足以宣称新普遍机制，因此不扩370M或正式因果确认。']
save('CAUSAL_MEMORY_ANALYSIS.md',ls)
ls=['# 多粒度弹性最小验证','','Head、intra-head channel、SSM state coordinate和旋转state subspace是不同轴。GHOST沿旧固定语言校准坐标；BASS-style只按本轮8×128输入估计联合经验Gramians并正交化，runtime在Conv/SiLU后投影B/C，未做官方完整SPAR/SPAR-R或顺序校准。不能当原论文完整复现或新混合算法。','',
'## 实际预算与质量（探索集）','','|配置|门禁|参数MiB|模型全部权重/buffer MiB|活跃缓存MiB|Eager单步ms|NLL|颜色/32|数字/32|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
mg={g['model']:g for g in r.get('multi_axis_gates',[])}
for n,g in mg.items():
 x=r.get('multi_axis_discovery',{}).get(n);times=g.get('eager_decode_seconds_per_token',[]);lat=f'{sum(times)/len(times)*1000:.3f}' if times else '—';ls.append(f"|{n}|{g['pass']}|{g.get('parameter_bytes',0)/2**20:.3f}|{g.get('all_resident_parameter_buffer_bytes',g.get('parameter_bytes',0))/2**20:.3f}|{g.get('cache_bytes',0)/2**20:.5f}|{lat}|{x['nll']['mean'] if x else '—'}|{x['memory']['color']['128']['correct'] if x else '—'}|{x['memory']['digit']['128']['correct'] if x else '—'}|")
ls += ['', '通道排序采用同一跨Head通道组的输入x权重能量×输出权重能量代理，不是SparseSSM或最优intra-head算法，失败不能否定所有通道裁剪。仅8自然文档、16召回族/任务，未训练，非独立确认；计时为batch1 Eager 128prefill后32步的5次热重复，不是同优化Graph部署结果。状态/通道新形状首次Triton编译较慢；channel56state122阶段因冷编译预算主动停止，116/122/30非标准混合形状留作NOT_RUN，未评价质量。v3仅继承已完成5配置、继续标准State32与两个旋转参考；队列墙钟包含编译，热延迟不含。','',
'Head20与State106/部分混合配置近缓存，参数和计算不相同。状态轴单独减少B/C投影，无法达到Head20的大投影权重减少；故另设Channel52、Head21State32、Channel56State30的近权重括号，实际差值以字节为准。不能称严格相等。','',
'Balanced模型保留完整基座与Packed投影buffer副本；registered parameter bytes没有包括这些额外buffer，其all_resident_parameter_buffer_bytes在analysis.json，不得用表中parameter列冒充真实部署总权重。紧凑state是实存，但峰值还受参考模型/工作区影响；本探索不作部署峰值容量胜出。','',
'全通道identity、全rank旋转logits/conv/SSM与Native映射、错误状态坐标负例，以及scan-step/cache均在原始门禁。被拒绝配置不评价。各排序校准配方不同：Head/坐标继承旧固定校准，balanced用新8×128语言输入。因此这是配置的实测Pareto，不能将优势全部因果归给压缩粒度。普通粒度组合若不能胜过已有state基线则停止新混合算法；没有量化Full/独立小模型的系统结论缺项继续保留。']
save('MULTI_AXIS_RESULTS.md',ls)
ls=['# 共享执行与有限数值修复','','## 同权重/同输入/同精度/同优化比较','','130M原Gradient，FP32 batch16，128prefill+128decode，9次热请求；Full适用同样CUDA Graph/Packed优化。未训练映射的速度不能拼接训练后Joint/Anchor质量。','',
'|路径|Heads|请求ms（重复区间）|所有唯一参数＋buffer MiB|cache MiB|峰值allocated GiB|','|---|---:|---|---:|---:|---:|']
for x in r.get('execution',[]):ls.append(f"|{x['engine']}|{x['heads']}|{ci(x['graph_request_ms'])}|{x['storage']['all_unique_storage_bytes']/2**20:.3f}|{x['cache_bytes']/2**20:.3f}|{x['peak_allocated_bytes']/2**30:.3f}|")
ls += ['', '|路径|Heads|热TTFT ms|Graph TPOT ms|Graph稳态tokens/s|峰值reserved GiB|', '|---|---:|---|---|---:|---:|']
for x in r.get('execution',[]):ls.append(f"|{x['engine']}|{x['heads']}|{ci(x['warm_ttft_ms'])}|{ci(x['graph_tpot_ms'])}|{x['batch']*1000/x['graph_tpot_ms']['mean']:.1f}|{x['peak_reserved_bytes']/2**30:.3f}|")
ls += ['', '吞吐为batch/实测稳态TPOT，不是完整请求吞吐；TTFT含prefill与相应缓存准备，未混入首次编译。完整请求时间、Eager TPOT、冷启动和capture在原始记录与analysis中分别保留。', '', '只有通过对应Native物理子模型交叉门禁（适用时）、全部128步Graph/Eager整请求和最终cache的配置才计时。共享83%在新校准输入relativeL2=2.000865e-5、maxabs=.0035095时被拒绝，原阈值2e-5不放宽；其空白是拒绝而非慢/快结果。不能拿旧E的共享83%速度补当前表。计时前释放参考张量；Graph池仍驻留于Eager计时，不能称Eager-only峰值。冷启动/首次gate/捕获另存，不把诊断Oracle计入主请求，也不把缓存后的首进程调用称从未编译过的冷系统。','',
'重复计时区间仅刻画这9次同进程热运行，不能代替跨进程/不同机器的性能稳定性确认；峰值reserved是分配器保留，不等于allocated或全部设备占用。', '', 'Hot预打包仅复制一个热宽度的分段输入投影与Conv，out_proj和norm保留共享view，恢复1次GEMM/1次Conv；真实额外副本完整计费。Shared为4GEMM/2Conv，少副本但更多启动/拼接；不声称低成本编译必然自动融合这些分段。未做大规模自定义Kernel、广泛compile搜索或混合会话serving。','',
'## BF16控制','','旧全部BF16窄4/4失败不变。新控制在128-token BF16 prefill后将SSM缓存转FP32，保留相同量化初态，两路径都如此；这不是全历史FP32 state或全BF16的等价验收。缓存扩大实际计费，无BF16窄性能或训练主张。','',
'|batch|宽度|新控制128步通过|','|---:|---:|---|']
for x in r.get('numerics',{}).get('bf16-fp32-state-v3',{}).get('rows',[]):ls.append(f"|{x['batch']}|{x['fraction']:.4f}|{x['pass']}|")
ls += ['', '## 跨块梯度','','原完整24层257输入94/96失败保留。新的长度/深度阶梯与原输入全链FP64诊断逐项保留，不以浅层通过或只更接近真值代替旧完整门禁。未执行动态训练。局部120/120通过与全链失败并存，只支持缩小定位范围，不足以证明唯一根因是浮点条件数或某个state-passing Kernel。','',
'|深度|比较|通过/梯度数|最大relativeL2|','|---:|---|---:|---:|']
for x in r.get('numerics',{}).get('gradient-ladder-v1',{}).get('rows',[]):
 gs=x['gradient'];ls.append(f"|{x['depth']}|{x['variant']}|{sum(g['pass'] for g in gs)}/{len(gs)}|{max(g['relative_l2'] for g in gs):.6g}|")
fullv=r.get('numerics',{}).get('full-fp64-vjp-v1',{})
if fullv:
 ls += ['', '### 原条件全链FP64（新增诊断，原失败不覆盖）', '', '|路径/参考|通过/96|最大relativeL2|', '|---|---:|---:|']
 for row in fullv['rows']:
  gs=row['gradient'];ls.append(f"|{row['variant']}|{sum(g['pass'] for g in gs)}/{len(gs)}|{max(g['relative_l2'] for g in gs):.6g}|")
 ls += ['', '同一原D校准输入、原seed847219、24层257Token，固定Native真实LM输出adjoint；FP64为完整纯PyTorch链，不是局部层真值。峰值与失败/OOM单列，比较更接近不等于绝对通过。', '', '新增原条件全链压力中，Native/单块各2/96、三块65/96达到原门槛，Native到FP64前向relativeL2约2.92e-6仍通过。这说明不能把原生路径视为全链梯度真值，也不支持只归咎state-passing backward。既有静态实际权重局部VJP通过不等于全链普遍正确；本轮训练仅报告其实际产生的模型与经验质量，新的训练机制需先解释并关闭这个全链数值边界。没有以loss下降放行。']
local=r.get('numerics',{}).get('local-all-vjp-v1',{})
if local:
 ls += ['', '### 同一实际局部输入/adjoint的24层定位', '', f"逐层固定Native真实输入及LM adjoint、独立FP64完整mixer，梯度通过{local['summary']['passed_gradient_checks']}/{local['summary']['total_gradient_checks']}。此测试只定位局部算子与全链传播的区别，不覆盖全链失败、不授权动态训练。"]
ls += ['', '原FP32 forward/.002/.0002/2e-5及梯度/.0002/.001/.0002未放宽，库安装和旧仓库未改。精确输入因果control失败证明容限不能外推所有序列，而非H2的自动反证或新科学效应。详见causal-numerical-v1。','',
'系统必需缺项：同一个达到质量门槛的训练权重/Adapter接入Shared/Hot，多tier图池和休眠状态全账本、量化Full、独立小模型及真实服务负载。当前不能宣称同质量弹性部署收益。']
save('SHARED_EXECUTION_VALIDATION.md',ls)
ls=['# Phase3F 下一步与阶段停止','','本轮停止，等待审核，不进入完整论文实验。公开发布仅安全导出的代码、协议、统计和报告，原始机器资料/数据/模型/私有LOG保留私有。','',
'|分支|当前阶段判定|进入下一步必须补的证据|','|---|---|---|',
'|结构保护与普通训练边界|CONDITIONAL GO|跨任务有用性须优于普通混合/阶段法/历史Anchor，多个训练seed及新关系模板；当前一seed不构成普遍算法|',
'|储存/传递/读出机制|CONDITIONAL GO，部分数值输入BLOCKED|严格相同对象/预算、更多独立族，解决被拒绝输入的精度边界；与已有因果追踪和carrier研究有实质区别|',
'|新的通用混合粒度剪枝算法|NO-GO（当前证据不足）|须超越GHOST/完整BASS+SPAR-R等强state压缩，而不是普通组合或不同预算优势|',
'|共享/少热tier执行工程|PARTIAL / CONDITIONAL GO；共享83%当前BLOCKED|Full共享和既有Packed点有效；共享窄Native门禁失败，不计时；仍需同质量训练模型和量化/小模型对照|',
'|复杂新恢复器/风险调度器|NO-GO|本阶段没有新增其必要收益空间，普通机制不是创新|',
'|动态兼容训练与普通BF16窄|BLOCKED|全链FP64压力也未通过，BF16窄控制仍失败；不启动新训练机制或BF16主性能|','',
'没有任何压缩配置通过语言＋两类记忆同时门槛。新结构相对普通混合的主检验未成立，因此完整论文实验及新复杂方法当前NO-GO；机制问题可以有限继续，不能把CONDITIONAL GO理解为已经具有新算法或系统贡献。', '', '## 优先研究计划','','1. 先审查新的独立质量点与强Full/Anchor控制；若没有语言＋两类记忆同时合格的压缩点，先做新的探索语料/课程机制，不沿用本确认集继续调参。不要把域修复的均值改善当绝对门槛通过。','2. 若结构对未训练数字查询的增量稳定，优先检验低预算跨关系泛化，而不是再造普通梯度加权排序；用新的第三关系、多query自由输出、多seed与第二模型确认。没有强基线增量就停止新算法。','3. 因果研究限定在明确干预对象：本层历史储存、跨层输出传输、当前读出。未来/Full donor只是Oracle；State范数或概率增益不能直接当部署排序。','4. 多粒度优先把官方state子空间/检索保护作为强基础；只有在独立等资源Pareto上出现未被解决的收益才研究新混合机制。','5. 共享工程优先少量热宽度预打包、alias检查与缓存预分配，Full同优化；没有真实同质量端到端收益不投入大型自定义CUDA。','',
'创新风险高：Romba、Residual Streams Read/Recurrent States Remember、BASS/SPAR-R、GHOST、Input-driven audit、ElastiLM与MatMamba已覆盖许多基础机制。当前不能承诺ICML/ICLR/NeurIPS新方法或MLSys/ASPLOS部署贡献。','',
'## 资源与可靠性','','原始成功与失败、配置/实际命令/代码Git/源码/权重/输入/执行库SHA及seal保留；仅CPU来源完整性PASS不等于数值或科学通过。']
s=r['resources'];ls += ['',f"独占GPU队列进程墙钟{s['exclusive_process_wall_seconds']:.2f}s={s['exclusive_process_wall_seconds']/3600:.3f}h（含编译/CPU），门禁等待{s['guard_wait_seconds']:.2f}s，争用退出{s['contention_exits']}。失败退出{s['nonzero_exits']}均保留。",'',f"遥测{s['telemetry_samples']}样本，覆盖段利用率积分{s['partial_covered_utilization_integral_seconds']:.2f}s，观测峰值{s['sampled_peak_mib']:.0f}MiB；缺失最早发现/部分gate，且在末次配对companion gate前结束，不能补估完整GPU活跃或峰值。",'',
f"原始执行来源/seal审计共{len(integrity['runs'])}项："+str({v:sum(x['status']==v for x in integrity['runs']) for v in sorted({x['status'] for x in integrity['runs']})})+'。Partial完整性验证不等于实验完成。', '', '完整8小时只是上限，不是必须消耗的预算。没有重复旧H1/H2大矩阵，没有370M扩展、大规模预训练或复杂恢复算法。训练不提供optimizer/RNG等价断点续训，本轮无中断训练重启宣称。']
save('NEXT_RESEARCH_PLAN.md',ls)
print('Rendered6 result reports, plus prospective protocol/literature=8 requested documents')
