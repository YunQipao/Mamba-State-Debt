"""Build review tables from recorded evidence, without running model experiments."""
import csv, json, math, statistics, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; private=ROOT/'results/private'; public=ROOT/'results/public'
def read(p):return json.loads(p.read_text())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
rows=[];formal_seconds=0;native=[];quality=[]
for size in ['130','370']:
 d=private/f'benchmark-{size}-final';s=read(d/'summary.json');formal_seconds+=s['wall_seconds']
 raw=[json.loads(x) for x in (d/'raw.jsonl').read_text().splitlines()]
 for strategy,seed in [('full',None),('static_prefix',None),('random',0),('random',1),('random',2),('gradient',None),('anchor',None)]:
  w=s['results'][f'wikitext/{strategy}/{seed}'];l=s['results'][f'lambada/{strategy}/{seed}'];t=read(d/f'timing-{strategy}-{seed}.json');rs=[x for x in raw if x['task']=='wikitext' and x['strategy']==strategy and x['mask_seed']==seed]
  row={'model':f'Mamba2-{size}M','strategy':strategy,'mask_seed':seed,'ppl':w['ppl'],'nll':w['nll'],'continuation_nll':statistics.mean(x['continuation_nll'] for x in rs),'delta_nll_ci95':w['paired_document_delta_nll_ci95'],'kl_full_to_baseline':w['kl'],'top1_agreement':w['top1'],'lambada_accuracy':l['accuracy'],'delta_accuracy_ci95':l['paired_delta_accuracy_ci95'],**{k:t[k] for k in ['prefill_mean_ms','prefill_std_ms','prefill_p50_ms','prefill_p95_ms','decode_mean_ms_per_token','decode_std_ms_per_token','decode_tokens_per_second','peak_allocated_bytes','peak_reserved_bytes','cache_bytes','replay_buffer_bytes']}}
  rows.append(row)
  native.append(f"|{size}M|{strategy}{'' if seed is None else ' seed '+str(seed)}|{w['ppl']:.3f}|{l['accuracy']*100:.2f}%|{t['decode_tokens_per_second']:.2f}|{t['peak_allocated_bytes']/2**20:.1f}|{t['cache_bytes']:,}|")
  quality.append(f"|{size}M|{strategy}{'' if seed is None else ' seed '+str(seed)}|{row['continuation_nll']:.4f}|{w['kl']:.4f}|{w['top1']:.4f}|[{w['paired_document_delta_nll_ci95'][0]:.4f}, {w['paired_document_delta_nll_ci95'][1]:.4f}]|")
save(public/'native_summary.json',rows)
with (public/'native_summary.csv').open('w') as f:
 w=csv.DictWriter(f,list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
mat=[];matrows=[];mat_seconds=0;matgate=[]
for size in ['130','370']:
 d=private/f'matmamba-{size}-final';s=read(d/'summary.json');mat_seconds+=s['wall_seconds'];matgate.extend({'model':size,**g} for g in s['gates'])
 for tier in [1,2,4,8]:
  p=d/f'tier-{tier}.json'
  if not p.exists():mat.append(f'|{size}M|{tier}|NOT RUN|NOT RUN|NOT RUN|NOT RUN|');continue
  j=read(p);t=j['timing'];matrows.append({'model':size,'tier':tier,**j})
  mat.append(f"|{size}M|{tier}|{j['ppl']:.3f}|{j['lambada_accuracy']*100:.2f}%|{t['decode_tokens_per_second']:.2f}|{t['cache_bytes']:,}|")
save(public/'matmamba_summary.json',matrows)
replay=read(private/'replay-benchmark-final/summary.json');replaytable=[]
for r in replay['rows']:
 replaytable.append(f"|{r['heads']}|{r['method']}|{r['mean_step_cuda_ms']:.4f}|{r['checkpoint_bytes']:,}|{r['input_buffer_bytes']:,}|")
failures=[];durations=[];times=[]
for d in sorted(private.iterdir()):
 if not d.is_dir():continue
 for name in ['cases.json','cases.jsonl']:
  p=d/name
  if p.exists():
   rs=read(p) if p.suffix=='.json' else [json.loads(x) for x in p.read_text().splitlines()]
   failures.append({'run':d.name,'recorded_cases':len(rs),'failed_cases':sum(r.get('status')=='fail' for r in rs),'resource_interrupted':any(r.get('status')=='resource_contention' for r in rs),'has_summary':(d/'summary.json').exists()})
 p=d/'summary.json'
 if p.exists():
  j=read(p)
  if 'wall_seconds' in j:durations.append({'run':d.name,'wall_seconds':j['wall_seconds']})
 p=d/'provenance.json'
 if p.exists():
  j=read(p)
  if 'unix_time'in j:times.append(j['unix_time'])
telemetry=[json.loads(x) for x in (private/'gpu_telemetry.jsonl').read_text().splitlines()]
# Field names are preserved as recorded, and monitoring is deliberately scoped.
save(public/'failure_inventory.json',failures)
resource={'native_formal_wall_seconds':formal_seconds,'matmamba_wall_seconds':mat_seconds,'recorded_run_wall_seconds_sum':sum(x['wall_seconds'] for x in durations),'recorded_run_wall_note':'May include resumed overlapping fixture cases and excludes interrupted runs without summary; not exact GPU kernel-active time.','per_run_wall':durations,'earliest_provenance_unix':min(times),'audit_unix':time.time(),'elapsed_since_first_recorded_run_hours':(time.time()-min(times))/3600,'budget_gpu_hours':50,'elapsed_ceiling_scope':'Wall elapsed since first saved model-run provenance; includes CPU/JIT/idle/downloads, not billed GPU time.','maximum_recorded_gpu_process_count':max((r.get('gpu_process_count',0) for r in telemetry),default=0),'telemetry_samples':len(telemetry),'telemetry_first':telemetry[0] if telemetry else None,'telemetry_last':telemetry[-1] if telemetry else None}
if telemetry:
 for k in ['memory_used_mib','gpu_memory_mib','memory_mib','used_memory_mib']:
  if k in telemetry[0]:resource['max_observed_nvml_memory_mib']=max(r[k] for r in telemetry if k in r)
env=read(public/'environment_tested.json')
birth=read(ROOT/'configs/execution_window.json')['project_initialization_unix']
if birth>0:
 resource['local_project_initialization_unix']=birth
 resource['project_elapsed_gpu_hours_ceiling']=(time.time()-birth)/3600
 resource['project_elapsed_ceiling_scope']='Desktop task workspace created before first tool action and any own CUDA tests. Includes all subsequent compile/failure/interrupted/idle time on a single GPU; upper bound, not measured kernel-active hours.'
save(public/'resource_accounting.json',resource)
seedstats={}
for size in ['130','370']:
 rs=[r for r in rows if r['model']==f'Mamba2-{size}M' and r['strategy']=='random'];seedstats[size]={'mask_seed_nll_mean':statistics.mean(r['nll'] for r in rs),'mask_seed_nll_sample_std':statistics.stdev(r['nll'] for r in rs),'lambada_accuracy_mean':statistics.mean(r['lambada_accuracy'] for r in rs),'lambada_accuracy_sample_std':statistics.stdev(r['lambada_accuracy'] for r in rs),'pooled_ppl_exp_mean_nll':math.exp(statistics.mean(r['nll'] for r in rs))}
save(public/'mask_seed_statistics.json',seedstats)
text='''# 第二阶段验收报告

日期：2026-12-03（Asia/Shanghai）。状态：**PARTIAL**。原生CUDA前置验收和两尺度、两类任务的既定小型正式矩阵完成；不宣称完整论文复现或完成记忆恢复研究。未实现 IDEAS.md 新方法，未执行 H1–H5，阶段在此停止，等待用户审核。

## 正确性检查

- 最终原生CUDA块级门禁293/293；窄模型优化定向复验101/101；130M及370M模型级各7/7；实际固定窄宽度补充16/16。独立FP64方程参考、官方ReplaySSM端口4/4及Freeze/Zero/Decay/Shadow/FixedReplay接口检查通过。正负例和逐层/Conv/SSM/logits数值见原始cases。
- **使用数值补丁**：IEEE + chunk256 + `fp64_cumsum`。仅官方Triton forward累计dt*A及差分使用FP64，状态/输出保持原精度，单Token原生CUDA更新未改。官方未修改路径及chunk16短prefix失败完整保留，不能以CPU/Python历史重算代替本次CUDA验收。
- 原阈值逐元素allclose和relative L2保留；未通过放宽阈值消除失败。FP32/BF16、groups1/4、batch1/2及cache负例范围不等同覆盖所有未来模型/硬件。

## 公平性及数据泄露检查

校准train8篇、validation16篇、最终WikiText test57篇×256预测tokens；LAMBADA正式128例。最初能力smoke的4篇Wiki及16例LAMBADA在正式矩阵前整体隔离，无按质量过滤。文本/token精确交叠、smoke与正式交叠均0。冻结revision、样例/token指纹与配置hash；近重复及预训练污染未获证明排除。所有同权重策略固定输入、窗口、配对样例；Gradient只用校准8篇，Anchor沿用历史固定先验，没有测试集调参。

## 原生Mamba2正式基准

2种规模×7策略×(57+128)=2,590条原始结果。FP32，batch1，30次同步wall计时（5次warmup），prefill128/decode32；没有CUDA graphs。130M head预算528/576，370M1440/1536，Anchor与uniform整数总预算匹配。质量是teacher forcing；LAMBADA为last-word多子词全部argmax匹配，使用teacher-forced目标前缀，非完整官方任务分数或自由生成分数。自由生成只列独立能力smoke。

|模型|策略|Wiki PPL|LAMBADA|Decode tokens/s|PyTorch peak MiB|Cache bytes|
|---|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(native)+'''

窄模型当前实现的实际decode均慢于Full。投影/Conv完整、SSM所选heads真实执行、RMSNorm/readout裁剪，但保留完整权重和稠密cache；gather/scatter/Python开销计入。缓存字节无节省，不将head数量或理论FLOPs当实际加速。计时不包含梯度校准；两模型校准单列见summary及calibration.json（不是训练优化）。

|模型|策略|Continuation NLL|KL(Full‖候选)|Top-1 agreement|配对ΔNLL 95% CI|
|---|---|---:|---:|---:|---|
'''+ '\n'.join(quality)+'''

CI为2,000次文档配对bootstrap，不是训练seed不确定性；accuracy配对CI保存在native_summary.json。Random三个mask seed全部保留，均值/样本标准差见mask_seed_statistics.json。130M seed0极端退化没有剔除；同一mask的物理裁剪与独立“完整原生状态更新+选中RMSNorm/readout”参考一致，固定窄宽增量/cache检查通过。现有证据不足以解释具体重要head或断言新的State Debt科学发现；未利用该异常更改正式协议。

## MatMamba官方checkpoint固定tier推理

官方代码commit锁定，原模型模块及官方130M/370M权重，无训练复现；调用项目全局数值补丁，同样先native增量门禁。补充cache审计另见matmamba-cache-gate-final，逐层Conv/SSM最终cache、克隆隔离与prefix1/128。GPT-2 tokenizer、FineWeb预训练，与原生Mamba2的NeoX/Pile不同，**本表PPL独立解释**。同一源文本窗口经NeoX解码后GPT-2重新编码，token数不同，不混排排名；各tier同token比较，2,000次文档配对统计独立保存。

|模型|tier分母|Wiki PPL|LAMBADA|Decode tokens/s|Cache bytes|
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(mat)+'''

## ReplaySSM与状态接口

官方output-only Triton kernel的独立导入/API端口，非完整vLLM集成或论文端到端复现。以下是A100 batch1、P64/N128、窗口8、16步预计算输入的warm-cache SSM组件，30次重复；包括ring元数据、flush、写回。不能外推为完整语言模型加速。检查state/output相对L2及max error；原始每步CUDA event与含初始化/派发wall均保留。

|heads|组件|平均每步CUDA ms|Checkpoint bytes|Input/ring buffer bytes|
|---:|---|---:|---:|---:|
'''+ '\n'.join(replaytable)+'''

Freeze、Zero、Decay-only、Shadow、固定hidden输入重放与完整模型重算仅完成既有机制接口正确性/成本记录，没有开展新恢复方法或Full→Narrow→Full系统研究。SkipRNN/VCRNN只称机制适配。CHASE官方代码/权重未确认，官方训练模型复现BLOCKED；ESSH/ESSSM保留文献参考。没有以简化冻结实现冒称这些论文完整复现。

## 资源与失败记录

原生正式矩阵wall合计 '''+f'{formal_seconds:.2f}秒（{formal_seconds/3600:.3f}小时）'+'''，包含校准、评估和计时，不是纯kernel时间；MatMambawall '''+f'{mat_seconds:.2f}秒（{mat_seconds/3600:.3f}小时）'+'''。全部可计量run wall、初次JIT、失败/中断与监控覆盖见resource_accounting.json。未保存summary的中断不能当零成本。单GPU桌面任务workspace创建至审计的全部elapsed作为包含失败、编译及等待的项目GPU占用保守上界，另列最早provenance观察窗口；两者都不等于实测GPU active计费。

PyTorch峰值只覆盖allocator；独立NVML 1秒监控从原生130M中途开始，最高观测不是整个阶段精确峰值。没有完整阶段功率积分。其他项目占GPU时只停止自身运行，正式计时检查进程独占；不影响他人任务。

保留官方数值误差、TF32、分组、M1 cache错误、环境依赖、网络、资源争用、所有旧Phase18失败与当前失败；failure_inventory只汇总机器可读cases，原始日志及历史审查另保留，不以最新PASS覆盖旧FAIL。

## 阶段判定与待办

**PARTIAL**：可复现的CUDA验收、固定宽度主对照、两尺度两任务矩阵已经完成；公开前仍需用户审查。未完成：CHASE官方复现、ReplaySSM完整serving复现、严格独立的大样本记忆召回基准、BF16学习权重两尺度正式质量矩阵、未修改官方kernel通过严格验收、第三方kernel移植的跨机器复验。短记忆选择题虽然4个模板均正确，只有4个独立模板，不能当32例记忆科研结果。

第三阶段建议仅列入审核议程：先在已验收接口上预注册固定换宽日程与可恢复窗口；再区分已有同轨迹replay/shadow与跨层输入轨迹偏差；最后审查历史信息可用性及全部缓存/重放成本下是否存在研究空间。严格沿用IDEAS.md H1–H5原文，不新增或修改假设。本阶段没有执行这些实验。

本机与服务器仅同步新项目；公开Git禁止权重、数据、私钥、token及服务器连接信息。只制作新仓库commit，不执行public push或force push。用户审核通过并明确授权后才公开推送或进入第三阶段。
'''
audit=read(public/'provenance_addendum.json')
invalid=sum(not r['original_git_fields_valid'] for r in audit['records'])
section=f'''## 来源记录检查

原始provenance有{invalid}份commit字段为空，dirty=False也无效：tar保留macOS UID导致服务器Git拒绝读取，旧记录器忽略错误。原件未修改。独立addendum对{audit['total_records']}份记录逐源文件SHA256核对，{audit['exact_source_matches']}份精确匹配历史已提交源码，全部config hash有效。canonical reproduction commit用于重现相同源码，不能证明当时实际HEAD或dirty状态；不得宣称原始Git记录完整。未公开新仓库的一处旧导出脚本服务器路径已从可公开历史清理，原始提交历史及映射另存private Git bundle。新项目根目录及.git所有权已修复，同步使用--no-same-owner，新记录器遇Git错误立即停止，metadata正负回归另存。该记录缺陷计入PARTIAL。

'''
text=text.replace('## 公平性及数据泄露检查',section+'## 公平性及数据泄露检查')
text=text.replace('没有完整阶段功率积分。',f"没有完整阶段功率积分。NVML覆盖期最高观测{resource.get('max_observed_nvml_memory_mib','NA')} MiB；任务workspace起算的单GPU elapsed保守上界{resource.get('project_elapsed_gpu_hours_ceiling',0):.3f}小时，低于50小时预算。")
(public/'STAGE2_REPORT.md').write_text(text)
assert resource.get('project_elapsed_gpu_hours_ceiling',resource['elapsed_since_first_recorded_run_hours'])<50, 'Elapsed ceiling exceeds pilot budget; audit cost before proceeding'
print(json.dumps({'native_rows':len(rows),'mat_tiers':len(matrows),'resource_hours_elapsed_ceiling':resource['elapsed_since_first_recorded_run_hours'],'all_mat_gates_pass':all(x['status']=='pass' for x in matgate)}))
