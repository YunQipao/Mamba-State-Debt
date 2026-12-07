# coding: utf-8
"""Render research decisions from sealed actual aggregates, never model predictions."""
import hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];DEST=ROOT/'research/phase3g'
def f(v):return f'{v:.5f}'
def interval(e,scale=1):return f"{e['mean']*scale:.5f} [{e['ci'][0]*scale:.5f}, {e['ci'][1]*scale:.5f}] (n={e['units']})"
def main():
 a=json.loads((DEST/'analysis.json').read_text());e=json.loads((DEST/'EVIDENCE_SUMMARY.json').read_text());assert e['status'] in ('PASS','PASS_WITH_QUARANTINE');assert e['analysis_sha256']==hashlib.sha256((DEST/'analysis.json').read_bytes()).hexdigest();st=a['static_confirmation'];stamp='证据：`analysis.json` SHA256 `'+e['analysis_sha256']+'`；原始版本、环境、权重及 seal 指纹见 `EVIDENCE_SUMMARY.json`。全部结果为真实执行，未运行不作零值。\n\n';reports={}
 table='|配置|ΔNLL 与同时校正区间|颜色 / 数字 / 方向（各256条、128族）|LAMBADA /64|联合门槛|\n|---|---|---|---|---|\n'
 for name in ('full','ghost2-112','ghost2-96','bass-112','bass-96','spar-64','sparr-64','sparr-112','sparfull-112','gradient-18','joint-18','gradient-21'):
  x=st[name];counts=' / '.join(str(x['memory'][t]['correct']) for t in ('color','digit','direction'));table+=f"|{name}|{interval(x['delta_nll_full'])}|{counts}|{x['lambada']['correct']}|{'PASS' if x['joint_usability_pass'] else 'NOT_ESTABLISHED'}|\n"
 reports['STATE_DIMENSION_BASELINES.md']='# State Dimension 强基线与独立功能确认\n\n'+stamp+'''采用130M、FP32，64篇新自然文档、三类各128个独立样本族；每族两个标签交换版本。主要记忆条件4事实、128个插入干扰Token，完整词表取argmax，非四选一。三个任务共享族身份，不能把它们合成384个独立族。Full探索能力及缺失键负对照先于确认检查。静态确认所有12条路径的接口门禁通过，不等于功能门槛通过。

'''+table+'''
State维度在112/96等预算下对语言损失明显优于未训练Head裁剪，但记忆优势并非在每个任务/每种Head排序上成立：96维BASS的颜色与方向不普遍优于Joint18。不能将语言优势扩大为全面功能优越。Full实际NLL、PPL及各延迟/8事实次要结果保留在aggregate；能力不足的次要条件不用于证明压缩机制。

GHOST2使用锁定作者代码的逐样本 sum((H*C)^2)、逐层重新校准及soft surgery，再独立验收Native物理提取；FP32适配器、独立校准数据及推理库不同于原论文环境。`ghost`是作者legacy评分，不能替代primary `ghost2`。先前PhaseE/F能量代理不算完整GHOST复现。BASS按照论文Gramian/SVD/正交投影公式，主线B=ΔBtilde并对共享组Heads平均；这是明确的公式级实现假设。SPAR采用谱尾分配，SPAR-R使用独立256个LAMBADA完整词探测、rp8/k6；`sparfull`把保护层保持128，是简单加强floor参考，不是原SPAR-R或本项目新算法。非均匀参考当前padding到物理128，不能领取紧凑缓存或速度收益。

`discovery-v1/strong/highbudget`的早期BASS/SPAR为pre-Δ代理；主线为`discovery-weighted-v1`及正式确认。原始Git、标签和失败记录均保留，不能混合。GHOST2的16384是每层/每秩的校准window-bank Token数，并非总forward计算：4个秩×24层的当前实现重复完整model forward共1572864个Token实例，另有校验/局部递归；原作者activation-caching优化未复现。4096个不同源Token、实际墙钟和重复计算应分别计账。固定三个Random96种子全部保留，其中一个发现集语言NLL约15.48；独立投影路径核查最坏文档与Native物理路径一致，只能排除该检查覆盖的实现不一致，不能擅自宣布根因。

预定门槛：ΔNLL上界≤0.1、每项记忆相对Full下界≥−5pp，单侧α=.05/48，配对族/文档Bootstrap10000次。最佳保护Full层参考的点估计接近Full，但颜色/数字区间仍略越过−5pp，非劣性尚未建立；这与“平均损失已超过5pp”不同。没有按结果放宽门槛或追加同一确认样本。算法贡献判断：现有强方法已覆盖主要静态收益，新的普通排序算法NO-GO；功能保持基线及有限独立扩展CONDITIONAL GO。
'''
 dyn=a['dynamic'].get('confirmation-dynamic-v1');assert dyn;dt='|冻结主对比（W8）|效应与校正区间|接受文档|实质效应判定|\n|---|---|---|---|\n'
 for r in dyn['contrasts']:
  status='BLOCKED' if r['status']=='BLOCKED' else 'SUPPORTED' if r.get('supports_practical_effect') else '未达到预定方向及0.02门槛';dt+=f"|{r['contrast']}|{interval(r['effect']) if 'effect' in r else '不可估计'}|{r['accepted_documents']}/{r['requested_documents']}|{status}|\n"
 reports['STATE_DEBT_BY_DIMENSION.md']='# Dimension弹性与历史可恢复性\n\n'+stamp+dt+'''
定义保持不变：F为相同Token一直Full；L为固定实际低维执行产生的逐层局部输入，从干净初态执行完整局部递归；A为实际降维/升维策略。Q在Conv/SiLU之后作用于B/C。Mamba2同一Head对全部State坐标共享标量衰减；固定Q下保留投影与局部递归一致，是已知代数性质，不是新理论。扩张补零不能从小状态恢复已丢弃分量。

Zero/Natural同时丢失缩减前的prefix分量，甚至drop-expand零gap也会损失信息；它不是纯粹缺少gap写入的实验。Decay Dormant保留并衰减prefix的互补系数，才能把缺少gap写入与历史初态损失分开，但活跃加休眠状态仍占完整容量。Head inactive衰减需额外完整dt投影，标为Oracle。Local精确重放用实际存在的层输入，不让恢复输出反向改写已记录历史；但输入日志与完整checkpoint均收费。

主要方向/效应按原锁判定，未显著不自动等效；区间在小范围也不声称做过未预注册的正式等效检验。W1/W32/W128、逐层Conv/SSM范数、方向余弦和交叉项均为次要结果，见曲线和原始state-errors。按向量关系 A−F=(A−L)+(L−F)，报告平方误差及2<u,v>，不相加范数。门禁拒绝不替换，超过25%的主cell标BLOCKED。比较Head与Dimension时缓存相近，但前者还改变即时D通路、投影和RMSNorm；观察到的差异不能全部归因于记忆容量。

恢复参考包括自然演化、prefix Freeze/Decay、有限32-token局部重放（零SSM初态，另有Conv预热）、完整局部重放、干净checkpoint+完整gap scan，以及从零状态重算prefix+gap。有限窗口不叫精确恢复；checkpoint+完整gap恢复固定Token历史的Full缓存/预测，不能修复此前已输出的Token。实际时间只属于带完整诊断的恢复子程序，不是部署端到端加速。新复杂恢复器仍缺乏超越这些基线的明确收益空间，NO-GO。
'''
 mt='|任务 / case / 策略|状态 / 接受完整族|正确 / Full正确 / 条数|Δ答案NLL区间|\n|---|---|---|---|\n';mem=a['memory_dynamic'].get('confirmation-memory-v1',{})
 for r in mem.get('cells',[]):
  if r['strategy'] in ('zero_natural','local_exact','full_gap_recompute'):mt+=f"|{r['task']} / {r['case']} / {r['strategy']}|{r['status']} / {r['complete_families']}|{r['correct']} / {r['full_correct']} / {r['rows']}|{interval(r['delta_answer_nll'])}|\n"
 reports['STATE_DEBT_BY_DIMENSION.md']+='\n事实在低维阶段写入、查询在恢复完整维度后进行，gap实际长度包含事实而非固定128。数字动态任务探索Native分段no-op拒绝3/8（37.5%），按预设停止线BLOCKED；没有换样本或放宽容限。颜色/方向只在共同完整配对族上报告；方向仅89/128族，按独立族完整性不足75%标BLOCKED，其结果只是诊断，不作为确认支持；颜色111/128族仍是数值选择条件下的证据，预定18个准确率对比（Local−Full及Zero−Local）的区间另存planned_accuracy_contrasts；数字阻塞名额不回收。下表NLL等诊断保守按108个显示名额校正，不扩展为新的确认假设或数字动态结论。\n\n'+mt
 ca=a.get('causal',{});cj=a.get('causal_joint',{});ct='|任务 / 覆盖 / 秩 / 干预|logit对比提升（描述区间）|\n|---|---|\n'
 for r in cj.get('cells',[]):
  if r['group']=='all24' and (r['rank'] in (96,128) or r['kind']=='ssm_and_conv'):ct+=f"|{r['task']} / {r['group']} / {r['rank']} / {r['kind']}|{interval(r['contrast_gain'])}|\n"
 reports['SUBSPACE_CAUSAL_ANALYSIS.md']='# 状态子空间的因果功能边界\n\n'+stamp+f"原始探索包含{ca.get('summary',{}).get('rows',0)}条干预结果；原始数值控制失败{ca.get('failed_gates',0)}项，全部保留。\n\n"+'''
Clean/Corrupted交换事实标签；写入、事实传递、查询前、最后读出时刻分开，操作SSM State、Conv、两流残差/输出的对象也分开。先检查no-op与完整状态替换。早期时刻正例应等于“Clean前缀+实际Corrupted后缀”的Native参考，并不保证等于整条Clean历史；遗漏这个区别会产生伪恢复。

原始单层/全Head子空间干预用rank1/32/96和状态能量坐标，随机方向在同rank/同层/同时刻匹配范数。读出干预只改当前H·C项，不直接写本层递归缓存，下游仍可传播。不同rank、不同对象、不同层数不是等预算重要性比较。完整/未来/反事实状态均是离线Oracle。

单层效果小不能推出状态不存信息：追加有限的连续8层组及全24层联合覆盖诊断，以排除覆盖过窄。它仅使用原有已接受的探索样本，非独立确认；跨秩/全层与8层组预算不同，不能靠它证明普遍角色分工。完整SSM+Conv正例的实际质量提升另存`causal-controls-v1`，不会只用接近零或饱和的概率论证因果性。主要效应为正确−反事实答案logit差及NLL。

'''+ct+'''
角色结论：本轮没有足够独立跨任务/跨模型证据建立新的普遍“储存/传递/读出”子空间分工。小样本、数值筛选、分布式冗余、读出/写入耦合均未完全排除。数字任务若未通过数值门禁不领取因果结论。新角色算法/普遍角色主张NO-GO；缺失的独立功能确认仍BLOCKED。普通activation patching、因果追踪及状态子空间分析均已有先例，见文献表，不认定为本项目创新。
'''
 gates={g['model']:g for g in a['static_confirmation_gates']};rt='|静态配置|实际Conv+SSM MiB/batch1|单模型与tier唯一storage MiB|功能门槛|\n|---|---|---|---|\n'
 for n in ('full','ghost2-112','ghost2-96','bass-112','bass-96','sparr-112','sparfull-112','gradient-18','joint-18','gradient-21'):
  g=gates[n];rt+=f"|{n}|{g['cache_bytes']/2**20:.6f}|{g['all_model_and_tier_storage_bytes']/2**20:.6f}|{'PASS' if st[n]['joint_usability_pass'] else '未建立'}|\n"
 rr=a['resources'];reports['RESOURCE_PARETO.md']='# 实际资源与功能Pareto边界\n\n'+stamp+rt+'''
这些是已经分配的tensor字节与去重storage，非FLOPs推算。State96与Head18的SSM核心同为13.5MiB；Conv是否保持完整历史导致总缓存略不同。均匀BASS仍保留完整输入/输出投影、Conv和模型权重，另存Q及执行buffer。GHOST Native坐标提取也切B/C投影与Conv通道。非均匀SPAR当前padding128，实际缓存仍Full大小，不把有效平均秩领取为实际缓存收益。表中单模型storage不是整套诊断进程的峰值；引用master、F/L/A、checkpoint、日志等共存时峰值更高。

'''+f"本轮累计独占实验子进程墙钟 {rr['exclusive_process_wall_seconds']:.3f}秒（{rr['exclusive_process_wall_seconds']/3600:.3f}小时，含CPU/编译），记录到的竞争退出{rr['contention_exits']}次；守卫等待{rr['guard_wait_seconds']:.3f}秒含每次固定5秒空闲检查。NVML采样峰值{rr['sampled_peak_mib']:.0f}MiB，利用率积分只覆盖启动采样后的区间，不能外推为全阶段GPU活跃时间或能耗。原始结果字节数以最终三方清单为准（analysis生成时快照{rr['raw_bytes']}字节）。\n\n"+('''预注册的State Dimension主确认候选没有同时通过冻结的语言+三任务记忆非劣性区间，按协议停止新的batch1/16/32部署时间矩阵。`execution.py`仅为准备好的条件原型，未运行的TTFT、TPOT、吞吐、Graph池和端到端时延均为NOT_RUN，不能拿旧阶段速度或理论维度下降拼接本轮质量。额外副本/旋转/转换/历史状态成本不能忽略；最佳保护层方案接近功能目标，但尚未取得已验收的紧凑执行闭环。
''' if not a.get('execution') else '已执行的条件性能矩阵、全部同精度Full/State-Full基线与独立batch/Graph验收见analysis execution字段；静态收益不等于动态收益。\n')+'''
恢复计时是诊断子程序，gap计时含逐层输入记录和衰减诊断，不能算部署延迟。Full-gap时间按文档/gap去重，因为同一次参考被复用于多个case；不得把这些副本当重复计时。Local需完整prefix checkpoint+实际层输入；Partial需有限输入+Conv预热；Dormant保留互补分量后没有SSM容量节省。完整历史重算可用Token日志而不用checkpoint，但费用包含完整prefix+gap。动态升降维峰值、真实多会话容量和CPU总存储节省均未建立。

系统结论：活跃缓存减少是实测事实；同质量端到端加速、低总驻留显存与动态部署收益仍BLOCKED。停止新系统优势主张，不能据此说所有State Dimension压缩都不可能加速。
'''
 aux=a.get('auxiliary',{});at='|seed / 目标|Joint−Gradient语言ΔNLL区间|颜色 / 数字 / 方向准确率差（pp）|\n|---|---|---|\n'
 for r in aux.get('structure_contrasts',[]):at+=f"|{r['seed']} / {r['objective']}|{interval(r['wiki']) if 'wiki' in r else 'NUMERICAL_REJECTED'}|"+' / '.join(interval(r[t],100) if t in r else 'REJECTED' for t in ('color','digit','direction'))+'|\n'
 reports['NEXT_RESEARCH_PLAN.md']='# 科研判定与下一步（停止等待审核）\n\n'+stamp+'''
|分支|本轮判定|依据与后续条件|
|---|---|---|
|State Dimension功能保持强基线|CONDITIONAL GO|语言显著优于同缓存Head；最佳已有保护层参考接近Full，但联合非劣性未建立且padding仍Full缓存。|
|新的普通状态排序/恢复算法|NO-GO|GHOST/BASS/SPAR-R及简单保护Full层、完整gap重算已是强基线，尚无独立且实质的新算法收益缺口。|
|Dimension与Head的历史债务边界|CONDITIONAL GO|保留本轮预注册对比及置信区间；需独立370M、更多负载及即时通路/RMSNorm受控实验后才有普适机制主张。|
|普遍储存/传递/读出角色|NO-GO / 确认BLOCKED|探索小、数值拒绝、预算/覆盖差异及先例较强，未获得独立新机制。|
|共享执行/同质量动态部署|BLOCKED|本轮功能区间门禁未通过，未追加正式时延矩阵；没有动态总显存和端到端收益。|
|BF16、完整跨块梯度|BLOCKED（继承）|未重跑旧失败、未宣称浅层检查解决完整门禁；不阻塞FP32静态状态研究。|

本阶段最有潜力的独立贡献候选是“压缩轴、功能保持与历史可恢复性的边界”，而不是发明普通状态剪枝或重放。当前只在130M、有限自然语料和四值关联任务中量化，尚不能视为竞争力论文已经成立。BASS检索保护、SinkState动态低秩、CompreSSM训练期压缩、ReplaySSM输入重放均有明显撞车风险；必须把新增主张限定到它们未覆盖并有独立证据的部分。

建议审核后才考虑三个顺序步骤：

1. 对已固定的SPAR-R/保护Full层112参考，用全新样本族做有功效的非劣性确认；依据当前配对方差预先定样本量，不能扩增当前确认直到过线。先完成紧凑与padding路径在batch1/16的原容限交叉验收，再实测包含Q、Full对照、Graph、权重及工作区的总成本。若已有简单方法达到功能/资源目标，停止新算法。
2. 仅扩展代表性96/112、gap128条件到370M和新文档，区分Dimension保留即时D/投影/RMSNorm与真正历史信息作用。增加state-only Head轴受控参照比扩大组合网格更有解释力。成功须重复超过预定实际效应或明确界定何时损失可忽略，不追求强行证明H2。
3. 只有上述确认留下实际质量与成本缺口，才讨论新的结构/训练方法。普通任务混合、检索保护和完整重算必须先作为强基线；没有同质量真实资源收益时，不开展系统方法论文的大规模实验。

辅助结构/训练复验为普通CE/KD、两个固定额外seed、83% Head20，未训练数字/方向任务。A/B自然131072预测Token；C/D固定总预算为自然65536+颜色65536；固定语言对照自然131072+颜色65536（多50%步数/Token）。因此固定总预算较差语言不等于容量不足，固定语言收益也不是等计算收益。每32步仅用新自然验证集选checkpoint，所有预定成功seed均评价。完整24层257-token梯度压力失败仍未解决；普通Native训练的实际经验结果不构成动态训练验收或新训练算法证明。

'''+at+'''
辅助结论必须逐seed、逐任务读取：只有两个seed都在新关系上显示同方向且超过强普通混合基线的校正区间增量，才能声称有限重复性；不能把两个seed的样本堆成双倍独立族，也不能以未显著自动证明普通训练等效。没有稳定增量就停止新结构排序算法；本轮不训练State Dimension新模型，不自动进入完整论文实验。

最终停止条件已执行：本轮GPU工作结束、原始成功/失败及Git/seal保留；同步并安全公开后等待审核。不能因先前Head恢复算法NO-GO否定全部State Dimension机制价值，也不能因语言NLL很小就忽略记忆损失。
'''
 for name,text in reports.items():
  p=DEST/name;assert not p.exists(),name;p.write_text(text)
 print('Five evidence-derived reports written; protocol and literature already frozen.')
if __name__=='__main__':main()
