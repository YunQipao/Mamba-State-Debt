"""Render decisions from frozen thresholds and actual CPU analysis, never tune experiments."""
import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;RAW=ROOT/'results/phase3e'
def load(p):return json.loads(p.read_text())
def save(name,lines):(HERE/name).write_text('\n'.join(lines)+'\n')
def fmt(x,n=4):return f'{x:.{n}f}'
def ci(x,scale=1):return f"{scale*x['mean']:.4f} [{scale*x['ci'][0]:.4f}, {scale*x['ci'][1]:.4f}]"
r=load(HERE/'analysis.json');q=r['confirmation'];full=q['full'];integrity=load(RAW/'integrity-v2.json');assert integrity['status']=='PASS'
passed_reversals=sum(x['pass'] for x in r['ablations']['reversal_confirmation']);s=r['resources'];gates=load(RAW/'confirmation-v1/gates.json');bytes_by={g['strategy']:g for g in gates};stage_budget=sum(v['prediction_tokens'] for v in r['training'].values())
lines=['# 重要性分析：功能分离不等于通用新算法','','2026-12-06，Mamba2-130M、FP32。校准8自然文档/16召回族；独立确认28文档/128召回族。Head固定64个通道，state dimension128；不同轴不混用。','',
'## 相同干预的分数与独立有限删除','',
f"同一post-norm Head读出gate：自然语言与查询目标的有符号删除导数Spearman={r['importance']['signed_gate_global_spearman']:.5f}，文档/族bootstrap95%区间{r['importance']['signed_gate_global_spearman_ci95_by_document_family']}；层内平均={sum(r['importance']['within_layer_spearman'])/24:.5f}，Top4平均重叠={sum(r['importance']['top4_overlap_per_layer'])/24:.4f}。不同目标的原始梯度量纲不同，按秩比较；低相关不是因果反转证明。",'',
'规则：s_language=max(0,mean(−∂CE/∂gate))，s_memory=max(0,mean(−∂CE_answer/∂gate))；Joint为各层两种秩之和，零分tie沿原Gradient排序。原Gradient是已有Gradient×Weight估计器，新增LanguageGate用于排除更换估计器的混杂。Memory校准使用已知查询/答案的离线监督，部署只有固定排序，不读取未来；校准成本另计。','',
'固定层0/12的两Head组使用同一种永久读出删除，M组−L组必须同时满足语言上界<−.01、查询损失下界>+.02，四比较校正：','',
'|层|语言M−L NLL同时区间|查询M−L NLL同时区间|严格反转|','|---:|---|---|---|']
for x in r['ablations']['reversal_confirmation']:lines.append(f"|{x['layer']}|{ci(x['language_M_minus_L'])}|{ci(x['memory_M_minus_L'])}|{x['pass']}|")
lines += ['',f'预设两组中{passed_reversals}/2通过。该有限结论不能外推所有Heads、层、任务或物理剪枝；物理删Head还改变RMSNorm分母，不能将读出gate直接称作物理剪枝真值。','',
'## 输入、读出时间与实际状态依赖','',f"同输入LM/末答案目标校准Spearman={r['matched_input']['same_input_lm_query_spearman']:.5f}。答案输入对应的最大查询梯度={r['matched_input']['unused_answer_input_max_gradient']:.3g}，时间分解最大代数残差={r['matched_input']['decomposition_max_abs']:.3g}。",'',
'历史读出gate不是SSM写入gate。尤其末层过去的out_proj不写回本层SSM，因此历史读出导数为零不证明本层没有记忆。额外层0/12/23、SSM/Conv/联合擦除，只用探索8文档/16族，详见analysis.json的state_erasure；它是另一种干预，不能拿两者分数差证明相同干预反转。','',
'额外32/128/512表示插入干扰长度，真实目标事实到查询距离见私有data-audit-v1/distances.json。所有事实/标签/缺键已独立解析。模板、词汇共享与预训练/近重复污染未被完全排除。查询任务主要是颜色键值检索；LAMBADA是另一个语言补全任务，尚无数字、多查询或跨模板确认。','',
'## 轨迹与非加性','',
'单层相同读出抑制的gap损失与未来W8损失、固定层对联合删除的非加性均在analysis.json。NLL本身非线性，联合损失非加性不独立证明新的递归定理。物理F/L/A新探索为256-prefill/128-gap/128-post，只8篇，不升级历史H1判定。inactive Conv与SSM均冻结，区别于早期全Conv持续更新策略；L需额外完整局部投影/卷积，为Oracle。','',
'|选择|W8 A−F|W8 L−F|W8 A−L|','|---|---|---|---|']
for n,x in r['schedule'].items():lines.append(f"|{n}|{ci(x['8']['A_minus_F'])}|{ci(x['8']['L_minus_F'])}|{ci(x['8']['A_minus_L'])}|")
lines += ['', '## 简单解释变量与稳定性', '', f"记忆分数分半校准Spearman={r['importance']['split_half_memory_spearman']:.4f}，只有16族，不等于跨任务稳定。", '', '|代理变量|与记忆删除导数的Spearman|', '|---|---:|']
for name,value in r['importance']['memory_score_correlations'].items():lines.append(f'|{name}|{value:.4f}|')
lines += ['', '名义衰减只用A与dt_bias，不含输入依赖dt；state/readout能量与梯度都只是有限校准代理。低相关不能排除更好的非线性解释，也不能证明独立因果机制。逐延迟、逐层分数保留在analysis.json；新增排序不读取确认标签。']
lines += ['', '误差向量分解、交叉项与余弦保留原始geometry；没有把两个误差范数相加当总误差。此处CI为探索性文档区间。','',
'文献风险：BASS/SPAR已报告层间记忆差异与检索保护预算；GHOST、输入驱动state audit也直接相关。新的证据应是受控Head功能与训练目标的边界，而不是给普通梯度/秩加权重新命名。']
lines += ['','## 本层状态与历史传输的反例','','以下仅16探索族，SSM查询前擦除；post-norm读出评分与本层储存不是同一干预。','','|层|Head组|SSM擦除查询ΔNLL描述性区间|','|---:|---|---|']
for x in r['state_erasure']:
 if x['component']=='ssm' and x['task']=='recall':lines.append(f"|{x['intervention'].split('-')[0]}|{x['intervention'].split('-',1)[1]}|{ci(x['effect'])}|")
lines += ['','高查询读出分数的Head，其本层历史状态擦除可能近乎无效，末层所选M组甚至为零；因此不能把它叫作长期储存关键Head。上游读出可能已把信息传到下游SSM，低本层擦除效应也不代表没有跨层历史贡献。同输入时间分解中层0历史读出L1占比约70%，末层为0，正说明储存、传输、当前读出需要分开。此探索不能替代新的独立状态因果确认。']
save('IMPORTANCE_ANALYSIS.md',lines)
lines=['# 等预算分配与来源审计','','旧代码只读、旧结果不覆盖。本轮INHERITANCE_AUDIT.json核对Phase13–24共12份源文件与已有库存SHA；基准旧提交3f155f04a589db9466796167e7bbc5785f6477b6，归档SHA45f639949a023b68b17a0f5ebb9aeb013e515160735a2626157503919ff86065。旧Phase18的53/192失败、校准/评价交叠与INT8基线继续保留。','',
'## 此前继承是否充分','',
'实际六份Phase3D best.pt逐层Head映射全部匹配原Gradient排序；50/67/83%分别每层12/16/20 Heads，没有Anchor。选择后的物理权重拷贝按原ID排序，不等于同步重排整个Full，更不等于多个宽度共享参数。完整两规模/三宽度/逐层原坐标与参数行列映射在HEAD_MAPPING_AUDIT.json；370M这里只是历史排序配方，不是本轮新训练/验收。','',
'当前历史Anchor为[0,1,5,15,20,21,22,23]，来自现有allocation接口；不冒充所有旧Phase的唯一Anchor集合。新Language/Memory Anchor由各自独立校准层评分选8层。Uniform20×24=480；Anchor8×24+16×18=480。校准代理失败也是结果，不能按确认重选层或改变执行顺序。','',
'全部新映射及50/67/83嵌套候选在私有mappings-v2/mappings.json、nested.json。低宽只生成配方，未在83%语言失败后扩大训练。','',
'## 独立不训练结果','',
'|模型|NLL|PPL|128干扰召回/256|LAMBADA/64|参数MiB|单序列缓存MiB|','|---|---:|---:|---:|---:|---:|---:|']
for n,x in q.items():
 if n.startswith('train-') or n=='historical83kd':continue
 b=bytes_by[n];lines.append(f"|{n}|{x['nll']['mean']:.5f}|{x['ppl']:.2f}|{x['recall']['128']['correct']}|{x['lambada']['correct']}|{b['parameter_storage_bytes']/2**20:.2f}|{b['state_cache_bytes']/2**20:.4f}|")
lines += ['', 'Full/State106是不同预算参考；其余Head候选均480Heads、相同参数与缓存字节。GHOST-state106保留全部Heads，仅删SSM坐标；与Head20缓存相近，但保留更多投影参数、计算不同，不能称同计算预算。GHOST为8×128 Full轨迹对角能量机制适配，无顺序再校准/有限窗口配方，不是官方完整复现。','',
'|预设结构比较|准确率差百分点及校正区间|NLL差及校正区间|预设联合收益通过|','|---|---|---|---|']
for x in r['untrained_contrasts']:lines.append(f"|{x['candidate']}−{x['reference']}|{ci(x['accuracy_delta'],100)}|{ci(x['nll_delta'])}|{x['structure_gain_pass']}|")
lines += ['', 'Random保留三映射，Random1原scan-step relative-L2=4.956e-5超过2e-5而被拒绝；没有用别的seed好结果替换，也没有把它的缺失质量当零。其余两映射完整报告。新AnchorMemory明显提高召回但语言恶化，不能只报其记忆分数。', '', '所有非Full窄候选仍未同时满足相对指定Full的语言/记忆门槛；同预算对Gradient有收益不等于Full可用性。']
save('ALLOCATION_RESULTS.md',lines)
lines=['# 结构选择与训练目标：2×2独立确认','','全部130M、FP32、rank8/alpha16、相同四格可训练参数、256更新×batch4×256预测位置=262144预测Token，lr搜索0次。另两Full控制参数更多，实际字节与成本单列。六运行总预测Token='+str(stage_budget)+'。validation按语言NLL＋查询NLL选checkpoint，之后一次性确认，未再调参。','',
'新训练自然语料为固定作者提交的PTB train，验证用8篇未使用短文章；不同于Phase3D的WikiText。PTB预处理与域差异限制跨阶段归因，不能把当前语言缺口认定为容量硬上限。原83%KD只作历史训练参考，不是同训练语料比较。','',
'|模型|NLL|对原Full ΔNLL同时界|128干扰召回/256|LAMBADA/64|Full可用性|','|---|---:|---|---:|---:|---|']
for n in ['full','historical83kd','train-A-gradient-lm','train-B-joint-lm','train-C-gradient-memory','train-D-joint-memory','train-full-lm','train-full-memory']:
 x=q[n];lines.append(f"|{n}|{x['nll']['mean']:.5f}|{ci(x['delta_nll_full'])}|{x['recall']['128']['correct']}|{x['lambada']['correct']}|{x['usable_128']}|")
lines += ['', 'Full质量门禁采用文档/族级单侧同时界：ΔNLL上界≤.1，召回差下界≥−.05；完整多延迟、概率、方差、区间在analysis.json。128族不是256个独立样本，更不是768个独立延迟样本。','',
'|固定训练比较|召回差百分点及校正区间|NLL差及校正区间|','|---|---|---|']
for x in r['training_contrasts']:lines.append(f"|{x['candidate']}−{x['reference']}|{ci(x['accuracy_delta'],100)}|{ci(x['nll_delta'])}|")
lines += ['',
'结构与目标均有作用：B相对A有效；普通记忆混合C已把召回提高到与D相同的主指标均值。D−C区间跨零且超出±5pp，既没有证明增量，也没有证明实际等效。不能由一个任务认定所有结构价值消失：D与C的LAMBADA为23/64与7/64，但这是预设次要、单seed小样本证据，不能反向改主检验。','',
'所有新窄训练模型语言损失仍远超Full+.1。记忆可由普通训练大幅恢复，不能说是不可逆容量丢失；语言缺口也不能在不同语料、有限预算下归因于纯容量。没有新增复杂损失、状态恢复器、多宽/动态训练、67%/370M扩展或完整论文实验。','',
'## 官方训练架构参考','',
'|插入干扰Token|MatMamba Full正确/256|MatMamba50%正确/256|Half−Full配对描述性区间(pp)|','|---:|---:|---:|---|']
for d in (32,128,512):lines.append(f"|{d}|{r['matmamba'][f'1-delay{d}']['correct']}|{r['matmamba'][f'2-delay{d}']['correct']}|{ci(r['matmamba_half_minus_full'][str(d)],100)}|")
lines += ['', '不同tokenizer/预训练/Head分解，不能与纯Mamba2直接比较原始NLL或训练成本。GPT-2 tokenizer的1024提示保留在日志；实际字符串未截断、round-trip验证、SSM缓存容量4096。该提示不是MatMamba位置embedding越界的实际错误；未核实所有预训练长度条件，长条件只按实测范围报告。','',
'单seed训练、28篇NLL文档、单颜色模板与64条LAMBADA是主要边界；bootstrap只反映输入抽样，不覆盖训练seed方差。']
save('MEMORY_RECOVERY_RESULTS.md',lines)
lines=['# 共享连续布局：参数零副本成立，部署收益尚未闭环','','原型先同步重排每层Head与z/x/dt、Conv、A/D/dt_bias、Norm及out_proj；层的执行顺序未改变。随后保留一个Full参数storage，以连续前缀/合法strided view建立tiers。支持范围为130M、FP32、ngroups1、固定headdim64。设备/精度迁移或反序列化之后必须重新绑定并检查alias，不能假设nn.Module.to永远保留这些别名。','',
'|Heads|Full参数唯一字节|含全部索引/A等buffer唯一字节|所有投影/Conv storage alias|','|---:|---:|---:|---|']
for k,v in r['shared_storage'].items():lines.append(f"|{k}|{v['parameter_unique_storage_bytes']}|{v['all_unique_storage_bytes']}|{all(x['in_alias'] and x['out_alias'] and x['conv_alias'] for x in v['views'])}|")
lines += ['', '这不是逻辑mask或只算view.numel：按底层storage指针和nbytes去重。原Packed Full/Narrow保留真实投影副本；本轮共享tiers没有复制这些矩阵，但完整Full权重仍驻留。独立物理83%模型权重更少，不能只对Packed Full声称部署容量优势。','',
'## 同优化静态请求','',
'128 Prefill＋128 Decode，GPU固定Token、9次热重复；warm-up、CUDA同步，首次调用/捕获单列。各配置独立进程；全部Graph与Eager完整请求logits/cache门禁通过才计时。Oracle/参考Tensor在计时前释放。Eager仍有Graph池驻留，peak按这个实际场景计，不能当Eager-only峰值。','',
'|batch|引擎/Heads|模式|暖TTFT ms|TPOT ms|请求ms|峰值GiB|唯一权重+buffer MiB|缓存MiB|','|---:|---|---|---:|---:|---:|---:|---:|---:|']
for x in r['performance']:
 if x['mode']!='graph':continue
 lines.append(f"|{x['batch']}|{x['engine']}/{x['heads']}|{x['mode']}|{x['warm_ttft_ms']['mean']:.3f}|{x['tpot_ms']['mean']:.3f}|{x['request_ms']['mean']:.3f}|{x['peak_allocated_bytes']/2**30:.3f}|{x['weight_and_buffer_unique_storage_bytes']/2**20:.3f}|{x['cache_bytes']/2**20:.3f}|")
lines += ['', '全部20个Eager/Graph测量点、CUDA流时间、tokens/s、冷/暖语义和重复区间保存在analysis.json。区间仅为本次会话重复，不是跨机器/多seed。此表全部是未训练原Gradient映射；不能把它的速度与另一个已训练Joint模型质量拼接。50%点未做本轮质量确认，也不能拿其速度配83%质量。','',
'## 动态与瓶颈','',
'动态只比较已有Freeze：Full128→Narrow32→Full32，独立已验收Packed路径交叉核查全部logits/cache，B1/16；不是动态训练。共享权重但保留Full dormant buffer＋compact active，实际字节与时间如下：','',
'|batch|缩宽|请求中位ms|active MiB|额外Full buffer MiB|','|---:|---|---:|---:|---:|']
for x in r['shared_dynamic']:lines.append(f"|{x['batch']}|{x['narrow']}|{sorted(x['times_seconds'])[len(x['times_seconds'])//2]*1000:.3f}|{x['active_cache_bytes']/2**20:.3f}|{x['retained_full_bytes']/2**20:.3f}|")
lines += ['',
'切换、gather/scatter单项带同步的孤立诊断及同输入gap/post NLL在原始rows；主请求不含这些额外计时同步。没有干净恢复checkpoint/Replay，因此buffer账本不是精确恢复账本。旧4R partition可移除冗余active副本，不能把当前双buffer当理论下界；保留所有休眠状态后也不等于总状态容量减少。','',
'原始Full投影布局为分段z/x/B/C/dt：窄view需要4次linear、2次Conv并拼接激活；Full只需1次投影/1次Conv。下面为Profiler诊断，不能代替主计时：','',
'|路径|5步CUDA kernel事件|Kernel事件总μs|','|---|---:|---:|']
for x in r['profile']['configs']:lines.append(f"|{x['engine']}/{x['heads']}|{x['cuda_kernel_events']}|{x['cuda_kernel_us']:.1f}|")
lines += ['',
'可消除项：tier权重副本、部分cache冗余；布局项：分段GEMM、Conv拆分/拼接、切换索引；硬件项：A100/FP32/小batch启动与非理想shape效率；信息项：可逆时休眠历史或重算数据必须实际保存/计费。不能将所有慢点归为架构固有，也不能把减少Head当真实加速。','',
'本轮独立物理窄点为Native；历史Phase3D已有更快Packed窄点，因权重/输入不同不并表，不能据本轮否定所有物理缩宽。后续系统判断必须补同输入Packed窄强对照。尚未把训练后的Adapter接入共享执行，未测多宽Graph池同时驻留/量化Full/独立小模型/真实serving。参数共享得到验证；同质量、同精度、同优化的弹性部署尚未成立。']
save('SHARED_LAYOUT_ANALYSIS.md',lines)
lines=['# 数值、数据与来源验收','','全部新数值在实际A100原生CUDA/Triton路径执行；没有用CPU或历史重算替代原生Step。FP32 atol=.002/rtol=.0002/relative-L2≤2e-5，梯度atol=.0002/rtol=.001/relative-L2≤.0002未放宽。继承已审核fp64_cumsum补丁与IEEE，未改安装库/旧仓库。','',
'共享B1静态176项通过，含100% Full同步重排、物理prefix/逐步缓存、branch隔离及错误out索引负例。10个正式性能配置的整请求Graph/Eager与最终全部缓存通过；Shared各batch/宽度另与独立Native物理子模型核查128全prefill＋32步及全部cache。旧缓存污染/遗漏Conv负例由已验收历史门禁继承，不伪称本轮全部重复。','',
'本轮新计时入口的Graph刷新地址问题在计时前修正；临时Prefill复制到图绑定cache，完整请求核验防止读旧状态。没有使用失效Graph路径的数据作为性能结果。','',
'## BF16','', '|batch|宽度|128步门禁|首个logits失败步|','|---:|---:|---|---|']
for x in r['bf16']:lines.append(f"|{x['batch']}|{x['fraction']:.4f}|{x['pass']}|{x['first_failed_logits_step']}|")
lines += ['', 'Full2/2通过，窄4/4失败；以前4步连续化控制不能外推长轨迹。未报告BF16窄性能。B16初版误用batch1 Session.feed而停止，修正接口后只补未完成B16，B1原数据保留。','',
'## 跨块梯度','', '|截断层数|比较|通过/总梯度项|最大relative-L2|','|---:|---|---:|---:|']
for x in r['gradient_depth']:lines.append(f"|{x['depth']}|{x['variant']}|{x['passed']}/{x['count']}|{x['max_relative_l2']:.3g}|")
lines += ['',
'新浅层129输入检查通过，不替代旧完整24层257输入94/96失败。长度/adjoint/模型条件不同，不据此断言错误仅由深度造成，也不认定SSD初态backward有bug。动态训练保持BLOCKED；六静态训练用原生完整scan及实际权重局部FP64 VJP/LoRA合并门禁，不使用in-place推理cache反向。','',
'## 数据、失败与来源','',
'新28确认文档/128族/64 LAMBADA，训练/校准/验证/确认精确隔离。独立解析历史839文档指纹/8488实体键，全部角色/历史精确交集0；原fact offset在重编码后不用于真实距离，以独立distances表为准。不宣称排除近重复、词汇模板共享或预训练污染。','',
'Null原仅1族不足，在确认前补全16探索族：Full68.75/68.75/62.5%，Null25/28.125/28.125%，三个条件均满足预设能力差值。没有按确认更换任务。','',
'CPU汇总v1因wiki/trajectory相同ID索引冲突失败；v2增加task键，保留v1并用5项统计正负回归。Mac原4项及新增后的5项普通统计测试均通过，但模型元数据wrapper缺transformers；服务器前瞻CPU回执通过，未安装修改Mac系统环境。','',
f"来源核验状态={integrity['status']}，核验{len(integrity['runs'])}个完整/partial目录。完整源文件从各原Git对象重建，对配置、实际执行库、权重/输入、结果seal逐项SHA；partial只做完整性复核，不补造原始Git或完成seal。详见私有integrity-v2.json与failure-ledger-v2。",'',
'科研失败保留：Random1数值拒绝、新Anchor语言恶化、所有窄模型未达Full联合质量、强记忆混合后主指标无结构增量、BF16窄/完整跨块梯度未解决。没有重复旧大规模H1/H2确认。']
save('NUMERICAL_VALIDATION.md',lines)
lines=['# 下一步科研决策：先补质量闭环，不启动完整论文实验','','本轮停止于Phase3E，等待审核；未push，未自动进入后续阶段。','',
'|路线|判定|依据与约束|','|---|---|---|',
'|重要性机制|CONDITIONAL GO（限定机制研究）|查询目标分数与物理选择有功能差异，但严格因果反转0/2未达标，且查询读出不等于本层储存；需进一步证伪|',
'|新的记忆感知排序算法|CONDITIONAL GO|不训练Memory对Gradient有收益，Joint对LanguageGate有收益；强混合C后D主召回无增量，现有文献覆盖广，需新的跨任务独立效用|',
'|质量补偿|CONDITIONAL GO|普通混合已恢复大部分颜色召回，复杂新损失NO-GO；所有窄训练语言ΔNLL约.55，未达可用性|',
'|共享连续布局|CONDITIONAL GO|真实少参数副本已证实；分段算子、cache与Graph成本尚未形成同质量部署收益|',
'|动态兼容/低精度窄训练|BLOCKED|完整跨块梯度和BF16窄未过，未启动动态训练|','',
'## 最值得继续检验的问题','',
'优先检验“结构保留与任务训练的替代边界”：颜色召回上普通混合替代了主排序收益，但LAMBADA仍出现结构差异。用新自然语料与多个记忆/查询类型，区分即时报色读出、跨层历史传递、本层SSM储存；用同输入目标、状态擦除和物理删除三种明确区分的干预。普通任务混合、LoRA、rank-sum不是创新。','',
'第二条为质量合格之后的共享执行工程，优先现有融合算子/编译/预分配cache，Full获相同优化，避免4GEMM代价；不立刻开发大型CUDA kernel。真正共享训练Adapter、多宽Graph池与休眠状态都需完整账本。','',
'## 进入后续分支的必要条件','',
'1. 质量路线：在新的独立确认上达到指定Full的NLL≤.1、记忆差≤5pp的区间门槛，并与同预算Full记忆适配比较。当前未满足；不能看本次确认后继续用同批数据调LR、改宽度或扩Token。先修正新自然语料/训练域，做新的前瞻协议。','2. 新算法：对普通记忆混合、原Gradient/历史Anchor/同估计器LanguageGate及状态轴强基线有可重复增量；至少补多seed、第二模型/第二查询类型，确认集独立。缺少增量则停止复杂评分/损失。','3. 动态训练：完整24层、原始257输入/adjoint条件的全部96项门禁通过；浅层通过不够。BF16分支还必须通过对应长轨迹B1/16 logits/全缓存；它不阻塞静态FP32机制研究。','4. 系统/部署：同一已训练权重/宽度、同精度和同优化Full，真实请求/峰值与多tier/Adapter/Graph/dormant成本，以及量化Full和独立小模型强对照。不能把本轮未训练共享速度与训练后质量拼接。','5. 论文新颖性：与BASS/SPAR的检索保护层预算、GHOST状态重要性、ElastiLM结构与Anchor、MatMamba嵌套训练、CHASE/Star Elastic兼容、ReplaySSM已有恢复明确区分。不同压缩粒度本身不是创新。','',
'若只有单模板召回或普通训练收益，保留边界/机制证据，不承诺ICML/ICLR/NeurIPS方法贡献。系统路线当前也不足以宣称MLSys/ASPLOS部署成功。新的复杂事后恢复器、风险预测器和调度器继续NO-GO。','',
'## 本轮资源与交付边界','',
f"队列独占执行进程墙钟（含CPU/编译）{s['exclusive_process_wall_seconds_including_compile_cpu']:.2f}s={s['exclusive_process_wall_seconds_including_compile_cpu']/3600:.3f}h，安全空闲检查{s['guard_wait_seconds']:.2f}s，争用退出{s['contention_exits']}。控制重启空档{s['control_restart_idle_gap_seconds']:.2f}s，非GPU活跃时间。",'',
f"后半段NVML覆盖{s['late_telemetry_samples']}样本，利用率积分{s['late_covered_utilization_integral_seconds']:.2f}s、观测峰值{s['late_sampled_peak_gpu_mib']:.0f}MiB；早期未覆盖，不补估全阶段活跃/峰值。每训练/性能独立PyTorch峰值另保留。首轮保守进程墙钟远低于10GPU小时预算。",'',
'代码/配置/源快照/权重与输入指纹/成功及失败原始文件均保留。训练last仅Adapter，当前没有optimizer/RNG等价中断续训；本轮无训练中断，已完成seal会跳过。更大规模前需完善真正的训练断点恢复。完整复现使用服务器项目独立venv；Mac镜像提供源码、结果和SHA，不声称Mac通过CUDA验收。']
save('NEXT_RESEARCH_PLAN.md',lines)
print('Rendered6 result/decision reports; protocol and literature maintained separately')
