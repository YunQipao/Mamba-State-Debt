"""Descriptive views of sealed primary windows, state vectors and bounded diagnostics."""
import hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads((ROOT/p).read_text())
def mean(v):return statistics.mean(v)
def main():
 dest=ROOT/'research/phase3h/SUPPLEMENTARY_DIAGNOSTICS.md';lines=['# 描述性时间窗、逐层误差与次要负面结果','','全部来自封存记录；不修改主检验，不把策略记录视为独立样本。以下均值/中位数是描述统计，不新增显著性主张。'];sources={}
 for model,run in [('130M','confirmation-dynamic130-v1'),('370M','confirmation-dynamic370-v1')]:
  base='results/phase3h/'+run;rr=read(base+'/rows.json');ss=read(base+'/state-errors.json');sources[base+'/rows.json']=hashlib.sha256((ROOT/base/'rows.json').read_bytes()).hexdigest();sources[base+'/state-errors.json']=hashlib.sha256((ROOT/base/'state-errors.json').read_bytes()).hexdigest();lines += ['',f'## {model}: 累积恢复窗口','','|路径/策略|W1 ΔNLL|W8|W32|W128|W8 KL(Full∥Candidate)|W8 Top1一致率|','|---|---:|---:|---:|---:|---:|---:|']
  for case in sorted({r['case'] for r in rr}):
   for strategy in ('zero_natural','local_exact'):
    aa=[r for r in rr if r['case']==case and r['strategy']==strategy];vs=[mean(r['windows'][str(w)]['delta_nll'] for r in aa) for w in (1,8,32,128)];kl=mean(r['windows']['8']['kl_full_candidate'] for r in aa);ag=mean(r['windows']['8']['top1_agreement'] for r in aa);lines.append('|'+case+'/'+strategy+'|'+'|'.join(f'{v:.6f}' for v in [*vs,kl,ag])+'|')
  layers=len(ss[0]['layers']);lines += ['',f'实际各层原始分解保留；这里固定展示第0/{layers//2}/{layers-1}层，均为逐文档中位数。相对L2均除以同层Full状态范数，不能将local与trajectory范数相加。','','|路径|层|Conv轨迹relL2|SSM局部relL2|SSM轨迹relL2|SSM总relL2|SSM交叉项/Full²|','|---|---:|---:|---:|---:|---:|---:|']
  for case in sorted({r['case'] for r in ss}):
   for i in (0,layers//2,layers-1):
    aa=[r['layers'][i] for r in ss if r['case']==case];vals=[statistics.median(x['conv']['trajectory_relative_l2'] for x in aa)]+[statistics.median(x['ssm'][k] for x in aa) for k in ('local_relative_l2','trajectory_relative_l2','total_relative_l2','cross_term_over_full_squared')];lines.append('|'+case+'|'+str(i)+'|'+'|'.join(f'{v:.6g}' for v in vals)+'|')
 lines += ['','累积W128包含早期误差，不能叫第128步瞬时损失。非重叠2–8、9–32、33–128的校正描述另见private temporal-both-v2.json。Conv和SSM耦合反馈意味着持续影响不等于纯SSM储存机制。','','## 次要事实数量/长度诊断','','仅前16个主确认族；2事实/32干扰与8事实/128干扰同时改变两因素，不能作为独立事实数量或延迟scaling。原始192输入未补造独立样本；过量数值拒绝仍BLOCKED。表中Full只统计共同接受族，不能替代全部输入的能力报告。','','|任务/事实/干扰|完整族/16|状态|Full/Zero/Decay/Local准确率|','|---|---:|---|---|'];rr=read('results/phase3h/secondary-history-v1/rows.json')
 for task in ('color','digit','direction'):
  for facts,delay in ((2,32),(8,128)):
   sub=[r for r in rr if r['task']==task and r['facts']==facts and r['delay']==delay and r['query']=='after'];index={(r['family_id'],r['variant'],r['strategy']):r for r in sub};families=sorted({r['family_id'] for r in sub});complete=[f for f in families if all((f,v,s) in index for v in (0,1) for s in ('zero_natural','decay_dormant','local_exact','full_gap_recompute'))];status='BLOCKED' if len(complete)<12 else 'CONDITIONAL' if len(complete)<16 else 'PASS'
   if complete:
    full=mean(index[f,v,'zero_natural']['full']['correct'] for f in complete for v in (0,1));vals=[full]+[mean(index[f,v,s]['correct'] for f in complete for v in (0,1)) for s in ('zero_natural','decay_dormant','local_exact')];cell='/'.join(f'{v:.3f}' for v in vals)
   else:cell='NOT_ESTIMABLE'
   lines.append(f'|{task}/{facts}/{delay}|{len(complete)}|{status}|{cell}|')
 lines += ['','192行输入继承的null_tokens均属于原4事实输入，是未使用的辅助字段；实际tokens/target/事实位置/标签交换由独立secondary-input-audit-v1.json验证。未用它报告null能力控制，不修改原输入。','','## Conv / SSM Oracle：8篇发现文档','','主确认之后的限定探索；不能替代80篇确认、不得相加Oracle收益或将Full信息当免费可部署策略。','','|控制|状态策略|W8 ΔNLL|','|---|---|---:|'];rr=read('results/phase3h/conv-ssm-diagnostic-v1/rows.json')
 for case in sorted({r['case'] for r in rr}):
  for strategy in sorted({r['strategy'] for r in rr}):
   aa=[r for r in rr if r['case']==case and r['strategy']==strategy];lines.append(f"|{case}|{strategy}|{mean(r['windows']['8']['delta_nll'] for r in aa):.6f}|")
 lines += ['','源文件SHA256：','',*['- '+p+': `'+h+'`' for p,h in sources.items()]];dest.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
