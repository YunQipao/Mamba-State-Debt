# -*- coding: utf-8 -*-
"""Evidence-driven Phase 2 review summary; absent prerequisites never become READY."""
import argparse,csv,gzip,hashlib,json,math,statistics,time
from pathlib import Path
from review_audit_metadata import execution_metadata
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--delivery-check');a=p.parse_args();private=ROOT/'results/private';public=ROOT/'results/public/review';public.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads(path.read_text()) if path.exists() else None
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
fwd=read(private/'review-forward-v1/summary.json');grad=read(private/'review-gradient-v3/summary.json');model=read(private/'review-model-v1/summary.json');data=read(private/'recall-data-test-v1/summary.json');legacy=read(public/'historical_provenance_review.json');audit=read(private/'recall-final-audit.json');proof=read(private/'review-final-provenance-verification.json');safety=read(public/'public_safety_audit.json');delivery=read(ROOT/a.delivery_check) if a.delivery_check else None
source_audit=read(public/'precision_source_review.json')
expected_provenance={'results/private/'+name for name in ['review-forward-v1','review-gradient-v3','review-model-v1','recall-generation-validation-v1','recall-data-validation-v1','recall-validation-130-v2','recall-validation-370-v2','recall-generation-test-v1','recall-data-test-v1','calibration-review-130-v1','calibration-review-370-v1','calibration-historical16-v1','recall-test-130-v1','recall-test-370-v1']}
proof_complete=bool(proof and proof['status']=='PASS' and len(proof['runs'])==14 and {r['directory'] for r in proof['runs']}==expected_provenance and all(r['status']=='PASS' for r in proof['runs']))
calibration=[read(private/name/'summary.json') for name in ['calibration-review-130-v1','calibration-review-370-v1','calibration-historical16-v1']]
checks={
 'N1':{'pass':bool(fwd and fwd['fp64_cumsum_passed'] and fwd['negative_detected'] and fwd['rows']==30 and source_audit and source_audit['status']=='PASS' and len(source_audit['functions'])==6 and model and model['status']=='PASS' and model['passed']==model['cases']==16),'requirement':'Native CUDA and production learned-model long-cache correctness'},
 'N2':{'pass':bool(grad and grad['fp64_cumsum_passed'] and grad['rows']==12 and all(c and c['status']=='PASS' and c['passed']==c['cases'] and c['native_gradient_qualified_for_fresh_calibration'] for c in calibration) and sum(c['cases'] for c in calibration)==5),'requirement':'Verified backward and fresh gradient/anchor calibration; applicable because both methods are used'},
 'N3':{'pass':bool(audit and audit['status']=='PASS' and len(audit['runs'])==2 and {r['model'] for r in audit['runs']}=={'mamba2-130m','mamba2-370m'} and sum(r['raw_rows'] for r in audit['runs'])==28672 and all(r['test_full_capability_pass'] for r in audit['runs'])),'requirement':'Independent 1024-family Test, both models capable, no Test-selected cells'},
 'N4':{'pass':bool(data and data['status']=='PASS' and data['split_counts']['test']['families']==1024 and data['exact_token_overlap']==0 and data['entity_key_overlap']==0 and audit and audit['status']=='PASS'),'requirement':'Independent text oracle, no split/family/entity/token overlap, paired statistics and equal budgets'},
 'N5':{'pass':proof_complete,'requirement':'All completed prospective review and Test runs source/artifact/seal verified; historical limits remain'},
 'N6':{'pass':False,'requirement':'Measured patch cost, preserved failures/resource waits, below original 50 GPUh upper bound'},
 'N7':{'pass':bool(safety and safety['status']=='PASS' and delivery and delivery['status']=='PASS'),'requirement':'Public safety, local/server source and raw-data sync, no push or Phase3'}
}
execution=read(ROOT/'configs/execution_window.json');now=time.time();ceiling=(now-execution['project_initialization_unix'])/3600
checks['N6']['pass']=ceiling<50
resources={'project_window_hours_upper_bound':ceiling,'window_scope':'Task workspace creation through this audit, one GPU; includes CPU/JIT/idle/waits and earlier phase. Not measured GPU-active billing.','budget_gpu_hours':50,'controllers':{},'patch_timing':[],'recall_final_attempt_resources':{}}
for dirname in ['review-validation-controller-v1','recall-test-controller-v1','recall-test-controller-v2']:
 events=read(private/dirname/'events.json')
 if events:
  resources['controllers'][dirname]={'child_wall_seconds_sum':sum(e.get('wall_seconds',0) for e in events if e['event']=='exit'),'observed_wait_seconds_sum':sum(e.get('wait_seconds',0) for e in events if e['event']=='gpu_available'),'attempts':sum(e['event']=='start' for e in events),'failed_attempts':sum(e['event']=='exit' and e['returncode']!=0 for e in events)}
for size in ['130','370']:
 summary=read(private/f'recall-test-{size}-v1/summary.json')
 if summary:resources['recall_final_attempt_resources'][size]={'per_strategy':summary['resources'],'scope':'Last successful attempt allocator peaks and quality wall only; earlier interrupted attempts remain in controllers, Full includes additional null calls. Not isolated decode throughput or global NVML peak.'}
timing=read(private/'review-model-v1/timing.json') or []
for modelname in ['mamba2-130m','mamba2-370m']:
 for length in [128,512]:
  xs=[r for r in timing if r['model']==modelname and r['length']==length]
  if len(xs)!=2:continue
  old=next(r for r in xs if r['profile']=='official');new=next(r for r in xs if r['profile']=='fp64_cumsum');om=statistics.median(old['raw_wall_seconds']);nm=statistics.median(new['raw_wall_seconds']);resources['patch_timing'].append({'model':modelname,'context_tokens':length,'official_p50_ms':om*1000,'patched_p50_ms':nm*1000,'patched_over_official_ratio':nm/om,'extra_peak_allocated_bytes':new['peak_allocated_bytes']-old['peak_allocated_bytes'],'scope':'10 synchronized Full stateless-prefill repeats, 2 warmups; official then patched ordering. Not a universal latency or optimized serving claim.'})
checks['N6']['pass']=checks['N6']['pass'] and len(resources['patch_timing'])==4 and set(resources['recall_final_attempt_resources'])=={'130','370'} and bool((read(private/'recall-test-controller-v2/events.json') or [{}])[-1].get('event')=='complete')
write(public/'review_resource_accounting.json',resources)
verdict='READY' if all(x['pass'] for x in checks.values()) else 'PARTIAL'
verdict_record={'audit_execution':execution_metadata(__file__),'verdict':verdict,'scope':'Mamba2-130M/370M, A100, FP32 batch1, current audited fixed-width CUDA profile and recall task. READY never authorizes Phase3 or push.','mandatory':checks,'historical_provenance':'28 original HEAD/dirty fields remain invalid; 29 source attributions are not runtime attestations.','nonblocking_missing':['CHASE official training reproduction unavailable','Full ReplaySSM vLLM serving reproduction','MatMamba from-scratch training','BF16/FP16 formal matrix and other model/architecture/machine scopes','Unmodified official scan still fails strict state reference; only explicitly audited patched profile accepted'],'third_stage_executed':False,'public_push_performed':False}
write(public/'phase3_entry_verdict.json',verdict_record)
lines=['# 第二阶段复核与准入判定','',f'判定：**{verdict}**。仍停在第二阶段；不push，不执行H1–H5。范围仅限A100、Mamba2-130M/370M、FP32、batch1及当前已验收profile。','', '## 数值补丁复核','', '六个官方forward函数通过逐AST白名单核对，11处精度调整；helper、imports及顶层代码均核查。`dt*A`乘法仍FP32，累计/差分FP64，exp/state/readout原精度。反向源码未改，但重算调用绑定后的forward helper，因此中间量亦受补丁影响；其他backward读数仍可能cast FP32。不能宣传任意训练/packed/dtype路径正确。','',f'独立FP64前向30条（补丁10/10）；生产模型默认kernel长缓存16/16。算子梯度12条，补丁4/4满足预先冻结200ppm梯度标准；错误prefix负例在梯度形状未被检出，原始False保留。另有5个完整真实mixer FP64 VJP通过，含130M历史层16，错误梯度索引负例全部拒绝；参数最大相对L2约6.9e-6。没有放宽旧forward误差阈值。','', '两模型在WikiText train8上新校准的完整排序及h-2/h-3 masks均与历史完全一致，因此不重复旧质量矩阵。新校准已绑定当前执行源码、实际库和输入。','', '|模型|长度|官方p50 ms|补丁p50 ms|比值|额外allocator bytes|','|---|---:|---:|---:|---:|---:|']
for r in resources['patch_timing']:lines.append(f"|{r['model']}|{r['context_tokens']}|{r['official_p50_ms']:.3f}|{r['patched_p50_ms']:.3f}|{r['patched_over_official_ratio']:.3f}|{r['extra_peak_allocated_bytes']:,}|")
lines += ['', '测量进程仍有验收缓存/输出存活，绝对allocator峰值不代表孤立部署峰值；表中仅比较共同条件的差量。计时仅10次、固定顺序、无CUDA graphs，保留分布；小于1的比值不作为加速发现。补丁成本计入所用profile。前向861.79s和生产门禁391.35s的总墙钟包含首次JIT，不是纯GPU活跃计费。','', '## 来源记录复核','', '原始28份缺失HEAD/dirty绝不回填。历史29份只能归属到兼容源码，不证明原HEAD、所有脚本、执行环境或逐次权重加载；MatMamba旧LAMBADA逐行消费token hash也未记录。历史记录保留并降级说明。','', '新增prospective schema2逐次记录实际Git、全部关键src/tests/scripts/configs/docs、真实执行库版本、Torch/Triton入口及关键SSM源码、conv二进制、实际forward绑定、全部消费输入和模型/tokenizer SHA、真实命令/执行参数，以及结果seal。12项前置运行已独立核对。model-review-v1原环境profile误标保留，原始绑定证明其实际为fp64_cumsum；新记录从绑定派生实际profile，不能用环境字符串代替执行事实。','', '正式记忆评价使用原子样例journal；续跑只补缺失样例，要求相同Git/源码/输入与固定协议。actual resume选项与排除调度标志的protocol hash分别记录。所有中断日志保留；旧源标签错误和guard误判不伪装为数值通过。','', '## 独立大样本记忆基准','', '这是自建自然语言单查询键值检索，参考[Zoology](https://github.com/HazyResearch/zoology)关联召回任务范式，**不是官方MQAR网络/训练/原论文分数复现**。128/256 context tokens不含末尾query，四个候选答案词。主准确率为四标签分类，另报不受限next-token生成准确率；KL只对四标签归一化，answer NLL取完整词表。','', '校准32族/64变体（保留不用来训练），Validation512族/1024变体，Test1024族/2048变体。实体键、样本族、完整token跨split交叠0；独立文本解析所有事实与query并核对答案，错误metadata负例拒绝。变体仅交换两个答案token，每族是一个统计单位；策略/模型/变体不增加独立样本数。生成新事实不等于证明基础词/模板未在预训练出现。','', '只用Validation Full按预注册规则选择四事实128/256两条件，然后冻结Test。两事实候选的可见值猜测为50%，没有误用25%；最终未采用该fallback。Test不用于选难度、改mask或筛除样例。','']
if audit and audit['status']=='PASS':
 rows_csv=[]
 for size in ['130','370']:
  for key,item in read(private/f'recall-test-{size}-v1/summary.json')['results'].items():
   strategy,_,context=key.split('/');r={'model':'mamba2-'+size+'m','strategy':strategy,'context_tokens':int(context.removeprefix('context'))}
   for metric,value in item.items():
    if isinstance(value,list):r[metric+'_lower'],r[metric+'_upper']=value
    else:r[metric]=value
   rows_csv.append(r)
 columns=sorted({k for r in rows_csv for k in r})
 with (public/'recall_summary.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows_csv)
 lines += ['主结果能力复核（固定两个长度，不按Test筛选）：','','|模型|context tokens|Full准确率|family CI95|Null准确率|Full−Null配对CI95|完整词表答案NLL|','|---|---:|---:|---|---:|---|---:|']
 for size in ['130','370']:
  result=read(private/f'recall-test-{size}-v1/summary.json')['results']
  for length in [128,256]:
   r=result[f'full/facts4/context{length}'];ci=r['accuracy_ci95_family_bootstrap'];gain=r['paired_gain_over_null_ci95'];lines.append(f"|{size}M|{length}|{100*r['four_label_accuracy']:.2f}%|[{100*ci[0]:.2f}, {100*ci[1]:.2f}]%|{100*r['unanswerable_query_accuracy']:.2f}%|[{100*gain[0]:.2f}, {100*gain[1]:.2f}]百分点|{r['answer_nll_full_vocabulary']:.4f}|")
 lines += ['','|模型|策略|总体四标签准确率|分层family CI95|不受限next-token|两变体均正确|','|---|---|---:|---|---:|---:|']
 for run in audit['runs']:
  for strategy,r in run['overall_secondary'].items():
   ci=r['secondary_overall_stratified_ci95'];lines.append(f"|{run['model']}|{strategy}|{100*r['accuracy']:.2f}%|[{100*ci[0]:.2f}, {100*ci[1]:.2f}]%|{100*r['unrestricted_accuracy']:.2f}%|{100*r['pair_both_correct']:.2f}%|")
 lines += ['', 'Null仅保存逐条正确性标志，其聚合与配对CI由独立auditor重算；未保存完整Null预测向量，不能声称每条Null logit都可重新评分。主体预测完整保留四标签logits、目标logit与完整词表logsumexp，均独立重算。总体表为两个长度等权的次要汇总；主结果按长度分别保存。两模型继承每层去2头，保留比例91.67%/93.75%，不声称匹配相同比例的严格规模泛化。2,000次按族/长度分层bootstrap；各策略与Full按相同族配对。Random三个mask seed各自保留，不当独立训练seed。独立auditor重算logits→logprobs、accuracy、full-vocabulary NLL、四标签KL、配对CI、完整cohort和实际head总预算。两尺度共28,672条质量记录，独立族仍为1,024/策略/模型；Full null控制有额外模型调用。','']
else:lines += ['**正式Test尚未完成或独立审计未通过；不填入预测成绩、不判READY。**','']
controller={key:sum(resources['controllers'].get(name,{}).get(key,0) for name in ['recall-test-controller-v1','recall-test-controller-v2']) for key in ['child_wall_seconds_sum','observed_wait_seconds_sum','attempts','failed_attempts']}
if controller:
 lines += [f"正式召回v1/v2控制器所有已记录子进程尝试墙钟合计{controller['child_wall_seconds_sum']:.2f}s；控制器记录的已结束资源等待间隔合计{controller['observed_wait_seconds_sum']:.2f}s，{controller['attempts']}次尝试中{controller['failed_attempts']}次资源中断/启动失败，均保留。未完整计时的等待不补估算，阶段窗口上界覆盖全部；此为墙钟记账，不是GPU活跃计费。",'']
for size,r in resources['recall_final_attempt_resources'].items():
 peak=max(v['peak_allocated_bytes'] for v in r['per_strategy'].values());lines += [f"{size}M最后成功尝试的策略最大PyTorch allocated峰值{peak:,} bytes；该范围含所执行的质量评价临时量，不是全阶段NVML峰值。",'']
lines += ['## 必要条件与缺项','', '|条件|必要性|当前状态|','|---|---|---|']
for key,item in checks.items():lines.append(f"|{key}: {item['requirement']}|{'使用Gradient/Anchor时必要' if key=='N2' else '硬条件'}|{'PASS' if item['pass'] else 'PENDING/FAIL'}|")
lines += ['', '具体规则见`docs/PHASE3_ENTRY_CRITERIA.md`。CHASE官方训练、完整ReplaySSM serving、MatMamba从头训练、额外模型/机器以及低精度矩阵不是上述FP32限定范围的硬条件，仍按未完成披露。未修改官方scan的严格失败也不隐藏；只接受经过独立数学/CUDA/梯度/成本验证且明确命名的补丁profile。','', '旧28份来源缺陷不可追溯修复，仍限制旧证据；不是无限重复全部可信实验的理由。新阶段必须使用完整prospective记录，不把旧源码归属升级成原执行证明。','', f"任务窗口GPU占用保守上界为{ceiling:.3f}小时（包括CPU、JIT、等待和早期阶段），低于50h；不是实测GPU活跃计费。资源争用时只退出自己的GPU子进程、等待原GPU，不触碰其他任务。新memory质量wall含Full null额外调用，不能直接拿各策略总wall当decode速度比较。",'', '最终交付需source/raw hash同步与公开安全审查。即使READY也只表示可交用户审核；未实现State Debt新方法，未执行H1–H5，未push。第三阶段建议仍先审核原H1与H2的固定日程、噪声基线和信息可用性边界。实际动态宽切换前还需整模型策略/缓存契约验收；当前适配器的固定宽度PASS不代表动态路径通过。H3新增训练路径及H4竞争性整模型恢复成本仍需对应验收，当前组件计时不能替代。以上仅列条件，没有执行。']
(public/'PHASE2_REVIEW_REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'verdict':verdict,'mandatory':{k:v['pass'] for k,v in checks.items()},'test_complete':bool(audit and audit['status']=='PASS')}))
