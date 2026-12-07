# coding: utf-8
"""Tables derived from sealed H measurements. Interpretations reviewed separately."""
import json,hashlib,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'research/phase3h'
def ci(e,scale=1):
 return 'NOT_RUN' if not e else f"{scale*e['mean']:.5f} [{scale*e['ci'][0]:.5f}, {scale*e['ci'][1]:.5f}], n={e['units']}"
def main():
 a=json.loads((D/'analysis.json').read_text());stamp='数据来自已封存H原始记录；聚合SHA256 `'+hashlib.sha256((D/'analysis.json').read_bytes()).hexdigest()+'`。门禁失败保留，未运行不填零。\n\n';text='# 计算路径与递归记忆解耦：独立确认\n\n'+stamp
 text+='每个Head的局部递归为 `H_t = a_t H_(t−1) + Δ_t x_t B_t^T`，读出包含 `H_t C_t + D x_t`，其后还有Gate、RMSNorm与输出投影。D绕过SSM State，但依赖Conv历史及上游递归输入，不能称无历史通路。普通Head裁剪同时改变这些对象；state-only Head保留完整即时路径，只减少SSM状态。\n\n'
 for model,d in a['dynamic'].items():
  text+='\n## '+model+'\n\n|路径|接受文档|W8 Local−Full ΔNLL（描述区间）|gap ΔNLL|\n|---|---:|---|---|\n'
  for name,r in d.get('cases',{}).items():text+=f"|{name}|{r['accepted']}/{d['requested']}|{ci(r['strategies']['local_exact'].get('8'))}|{ci(r.get('gap_delta_nll'))}|\n"
  text+='\n|冻结主对比|W8效应与多重校正区间|判定|\n|---|---|---|\n'
  for r in d.get('contrasts',[]):text+=f"|{r['name']}|{ci(r['effect'])}|{r['status']}|\n"
 text+='\n`full-noD`实际保持全部SSM状态，只将Gradient75%选择之外的D通道置零；并非把所有D清零。`joint-selectedD`则在Joint-state-only基础上抑制Joint未选Heads的D，其后`joint-selectednorm`再使用窄Norm。\n\n主对比130M四槽、370M三槽分别校正，不宣称全七槽统一FWER。所有恢复后的策略使用相同完整宽度、权重和实际Token。L按窄执行已产生的逐层输入独立更新，不允许修复输出改写过去输入；Full反事实不是所有任务的质量最优上界。W1/32/128、KL、agreement和逐层Conv/SSM分解见原始记录。\n\n普通Head与state-only之差可定位组合的即时路径/归一化影响，不能把全部差值命名为某一个D参数的独立贡献。BASS与Head选择的校准/子空间不同，等缓存不证明一种轴普遍优越。370M用24/32 Heads与96/128维；其Coordinate96是固定原坐标前缀，不是130M作者GHOST坐标的跨模型移植。\n'
 (D/'COMPUTATION_MEMORY_DECOUPLING.md').write_text(text)
 st=a['static'];layout={r['candidate']:r for r in json.loads((ROOT/'results/phase3h/confirmation-static-v1/layouts.json').read_text())};text='# 紧凑非均匀State Dimension与功能保持\n\n'+stamp+'固定继承G的基、GHOST坐标、SPAR-R六个保护层及Full保护floor，不用H确认结果重新选层。主确认80篇文档、各任务512族/1024变体；任务共享族身份。16个单侧非劣性名额，语言上界≤.1、逐项记忆下界≥−5pp。\n\n|配置|ΔNLL同时界|颜色/数字/方向正确（各1024）|联合非劣性|实存Conv+SSM MiB/b1|\n|---|---|---|---|---:|\n'
 for name in ('full','ghost2-112','bass-112','sparr-112','sparfull-112'):
  r=st[name];counts='/'.join(str(r['memory'][t]['correct']) for t in ('color','digit','direction'));text+=f"|{name}|{ci(r['delta_nll_full'])}|{counts}|{r['joint_usability_pass']}|{layout[name]['cache_bytes_batch1']/2**20:.6f}|\n"
 text+='\n|配置|颜色准确率差pp|数字准确率差pp|方向准确率差pp|\n|---|---|---|---|\n'
 for name in st:
  text+=f"|{name}|"+'|'.join(ci(st[name]['memory'][t]['delta_accuracy'],100) for t in ('color','digit','direction'))+'|\n'
 text+='\n## 布局验收与计算成本\n\n原生直接N路径的紧凑/padding scan+step通过；长形状冷ptxas编译导致pilot主动停止，只保留已完成候选，未伪造完成seal。替代路径持久缓存按实际逐层秩分配，scan临时补零到128并计入工作区，step仍用实际N；新的513-token及scan/step对照通过。它实现真实持久状态存储减少，不代表scan计算维度也减少。\n\n130M校准文档的Full分段no-op拒绝保留（14/15相关集合记录中唯一失败），静态只要求其实际使用的整段Native及紧凑门禁。370M新验收12/12。动态每篇/每个记忆输入另外过Native门禁；不能借静态PASS掩盖动态失败。错误索引、遗漏Conv、分支隔离及空缓存检查均保留。原.002/.0002/2e−5门槛未放宽，无新数值补丁。\n\n'
 for name in ('sparr-112','sparfull-112'):
  l=layout[name];text+=f"{name}实际秩：`{l['description']['effective_ranks']}`；持久物理秩与有效秩相同。Q/模型全部storage {l['model_and_used_tier_storage_bytes']/2**20:.6f} MiB，Q {l['basis_bytes']/2**20:.6f} MiB。\n\n"
 text+='未证明的非劣性不等于平均损失超过5pp；确认失败后不追加样本、改保护层或放宽门槛。GHOST为锁定作者算法产生的固定映射，BASS/SPAR是明确的公式级实现及Full-floor加强参考，不称本项目新算法。\n'
 (D/'COMPACT_STATE_VALIDATION.md').write_text(text)
 h=a['history'];text='# Prefix丢失与gap漏写的功能影响\n\n'+stamp+'固定Q下，每层在实际局部输入轨迹上：`H_L = (H_prefix * decay) + gap_writes`。互补子空间分量分成旧信息P与新写入G；Zero缺P和G，Decay Dormant保留P而缺G，Local恢复二者。Freeze保留未衰减P，不等于Decay。不同state坐标同一Head共享标量衰减，不能假设天然各有遗忘率。\n\n|任务/目标写入位置|完整族/64|门禁状态|\n|---|---:|---|\n'
 for name,r in h.get('completeness',{}).items():text+=f"|{name}|{r['accepted']}/{r['requested']}|{r['status']}|\n"
 text+='\n|任务/位置|主对比|准确率差pp及校正区间|状态|\n|---|---|---|---|\n'
 for r in h.get('contrasts',[]):text+=f"|{r['task']}/{r['placement']}|{r['contrast']}|{ci(r['effect'],100)}|{r['status']}|\n"
 text+='\n`prefix_drop`为Zero−Decay，`gap_writes`为Decay−Local，均在恢复Full后的查询评价；18个预留名额不因阻塞而回收。区间以同一族两个标签交换版本为单位，不将策略记录当独立样本。方向prefix在pilot即BLOCKED，其他单元仍须确认自己的完整性；门禁筛选后的结果有选择偏差，不外推全部请求。\n\n|任务/位置|策略（查询恢复后）|正确/Full正确/条数|答案ΔNLL|正确−反事实logit差变化|\n|---|---|---|---|---|\n'
 for r in h.get('cells',[]):
  if r['query']=='after' and r['strategy'] in ('zero_natural','decay_dormant','local_exact','full_gap_recompute'):text+=f"|{r['task']}/{r['placement']}|{r['strategy']}|{r['correct']}/{r['full_correct']}/{r['rows']}|{ci(r['delta_answer_nll'])}|{ci(r['delta_logit_contrast'])}|\n"
 text+='\n查询期间保持低维的结果、Freeze、有限32-token零初态重放及gap-writes-only Oracle在原始记录。后者从Local减去prefix分量，是离线Oracle，不能部署；Local要求干净checkpoint与实际层输入日志。完整gap重算使用原Token与Full checkpoint；局部精确不能自动等同全反事实轨迹，Full也未必给出每道记忆题最好的答案。Zero的全部损失不得归于gap。\n\n次要2事实/32干扰与8事实/128干扰只用同一批前16族，原始来源已在确认前冻结；不是新增独立族或主门槛替换，能力/数值不合格的条件不作scaling law或普遍长期记忆结论。\n'
 (D/'HISTORICAL_LOSS_ANALYSIS.md').write_text(text)
 print('Derived three result reports from sealed analysis; resource/decision reports require final measured inventory.')
if __name__=='__main__':main()
