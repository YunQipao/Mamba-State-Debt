"""Render actual fixed-checkpoint resource measurements without invented serving claims."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];r=json.loads((Path(__file__).parent/'analysis.json').read_text());raw=ROOT/'results/phase3d'
lines=['# 质量、时间与存储：静态点已有收益，同质量弹性尚未成立','',
 '130M、FP32、batch1/16，Native与Packed均有Eager/Graph。质量绑定同checkpoint和宽度。每条件9次热重复，独立门禁含Native logits、全部Conv/SSM缓存及Graph/Eager；32条件全部通过。请求为GPU上固定Token的128 Prefill+128 Decode，非网络serving或自由生成请求。稳态TPOT另测32步，吞吐=B/TPOT；TTFT是独立测得暖Prefill/下一logits，不由请求减Decode估算。','',
 '## 各模型最快请求点','',
 '|batch|模型|引擎/模式|暖TTFT ms|TPOT ms|tokens/s|请求ms|相对最快原Full改善 [描述性95%区间]|独立test ΔNLL|',
 '|---:|---|---|---:|---:|---:|---:|---|---:|']
for batch in (1,16):
 for name in ('full','full-lm','w50-ssm','w67-kd','w83-kd'):
  v=min((x for x in r['performance'] if x['batch']==batch and x['strategy']==name),key=lambda x:x['request_ms']['mean'])
  t=next(x for x in r['ttft'] if x['batch']==batch and x['strategy']==name and x['engine']==v['engine'])
  ci=v['gain_ci95_descriptive_conditional_best_full'];tp=v['decode_ms']['mean']
  lines.append(f"|{batch}|{name}|{v['engine']}/{v['mode']}|{t['ttft_ms']['mean']:.3f}|{tp:.4f}|{batch*1000/tp:.0f}|{v['request_ms']['mean']:.3f}|{100*v['gain_vs_best_full']:.2f}% [{100*ci[0]:.2f},{100*ci[1]:.2f}]|{v['quality_delta_nll']['mean']:.5f}|")
lines += ['',
 '改善区间仅对本次GPU会话9个时序重复bootstrap，条件于已选最快Full引擎；不是多seed/多机器区间。所有64个引擎/模式测量点和未训练子模型在analysis.json，不只保留最快点。主Full为相同适用优化下的原始Full；Full LoRA同预算质量更强，其运行也完整保留。','',
 'batch16的83%训练模型确有约6%静态热请求节省，但独立语言门槛未通过、召回17/64 vs Full50/64。50%约25%的节省对应ΔNLL约1.51与零召回。batch1的83%反而慢于最快Packed Full。因此本轮没有同质量、跨batch稳定的动态收益。没有测动态切换、恢复或新调度器，不能将这些静态时间套作动态净收益。','',
 '## 实际Tensor尺寸与驻留字节','',
 '|宽度|Heads|in_proj行数|内部/Conv通道|SSM每样本形状|cache MiB/样本|',
 '|---|---:|---:|---|---|---:|',
 '|Full|24|3352|1536 / 1792|24×64×128|18.65625|',
 '|50%|12|1804|768 / 1024|12×64×128|9.37500|',
 '|67%|16|2320|1024 / 1280|16×64×128|12.46875|',
 '|83%|20|2836|1280 / 1536|20×64×128|15.56250|','',
 '保留768维残差、groups=1、共享B/C共256通道，真实缩小投影、Conv、SSM、Norm与输出投影列，不是逻辑mask。以下独立进程Graph峰值包含真实工作区、Packed临时prefill缓存与向捕获地址复制，不含Full Oracle或用于比较的logits/cache快照。','',
 '|独立进程，batch16|引擎|合并权重MiB|额外tier MiB|active cache MiB|PyTorch峰值GiB|',
 '|---|---|---:|---:|---:|---:|']
for v in r['isolated_memory']:
 lines.append(f"|{v['strategy']}|{v['engine']}|{v['weight_bytes']/2**20:.3f}|{v['packed_extra_bytes']/2**20:.3f}|{v['cache_bytes']/2**20:.3f}|{v['peak_allocated_bytes']/2**30:.3f}|")
lines += ['',
 '顺序测量的Graph池/分配历史会抬高某些峰值，故补了五个独立进程核查。比如原Full Packed顺序约3.04GiB、独立约2.15GiB，83% Packed顺序约2.77GiB、独立约1.59GiB。原顺序值仍保留；不能把它当各点的独立最小部署需求。Eager是在已捕获Graph驻留时测量，其延迟有效，峰值不能当无Graph的独立Eager峰值。NVML还包括上下文、驱动和保留内存，与PyTorch allocated定义不同。','',
 '快的Packed路径保留native物理权重加tier副本：83%两者约728MiB，反而高于Native Full单权重约492MiB。Native Full独立Graph峰值约0.90GiB，低于83% Packed约1.59GiB。速度与存储需要分别取Pareto，不能只与Full Packed比较就声称容量优势。','',
 '单独Native静态83%权重比Full少约11.1%，缓存少约16.6%，这是实际字节收益。可逆弹性若仍需完整权重、inactive状态/干净checkpoint及多个预打包tier，不能沿用静态小模型占用；例如batch16完整cache约298.5MiB，83% active约249MiB，另保留完整checkpoint就超过Full本身。LoRA合并后无额外推理分支；独立保存的Adapter、训练teacher与optimizer不属于免费资源。','',
 '本轮没有实际显存受限并发/SLO或混合宽度调度，不能用cache字节线性外推已验证并发容量。图的颜色只表示实际权重+tier+active cache字节，不包含Graph/临时区；完整峰值应读本表与原始JSON。','',
 '## 训练资源与冷启动','',
 '|方法|预测Token|可训练参数|进程墙钟s|首训练步s|其余训练步中位s|训练窗口PyTorch峰值GiB|',
 '|---|---:|---:|---:|---:|---:|---:|']
events=[json.loads(s) for p in raw.glob('queue-*/events.jsonl') for s in p.read_text().splitlines()]
for name,v in r['training'].items():
 steps=[json.loads(s) for s in (raw/name/'steps.jsonl').read_text().splitlines()]
 wall=sum(e['seconds'] for e in events if e['event']=='exit' and e['output']=='results/phase3d/'+name)
 lines.append(f"|{name}|{v['prediction_tokens']}|{v['trainable_parameters']}|{wall:.2f}|{steps[0]['step_seconds']:.3f}|{statistics.median(x['step_seconds'] for x in steps[1:]):.4f}|{v['peak_allocated_bytes']/2**30:.3f}|")
s=r['resources'];lines += ['',
 '六个实际训练配置共1572864预测Token。训练窗口峰值含完整teacher驻留，但在baseline validation后重置，不覆盖此前冷编译瞬时峰值；全程NVML采样峰值另列。临时D0正确性SGD不复用为模型训练。首步和首次prefill/捕获时间保留，主性能排除编译。磁盘Triton缓存继承，首次进程调用不能冒充干净磁盘冷启动。','',
 f"所有GPU队列进程墙钟合计{s['queue_process_wall_seconds']:.2f}s（{s['queue_process_wall_seconds']/3600:.3f}h，含CPU/加载/编译），固定独占门禁等待{s['guard_wait_seconds']:.2f}s，争用退出{s['contention_exits']}。6次非零应用退出均保留：4次初始D0、1次跨块VJP门禁、1次主动终止旧性能脚本。没有把它们从资源分母中删除。",
 f"NVML单进程采样覆盖{s['nvml_single_process_sampled_seconds']:.2f}s，利用率积分约{s['nvml_active_equivalent_seconds_estimate']:.2f}s；仅覆盖部分阶段，遗漏早期D0及最后独立显存probe，不能当总活跃计费。采样峰值{s['sampled_peak_memory_mib']:.0f}MiB。进程墙钟上界远低于22 GPU小时预算。",
 '',
 '## 判定与证据','',
 '存在真实静态计算与部分存储收益，尚无同时满足语言/记忆质量和动态兼容的应用点。系统路线CONDITIONAL GO；新恢复器/调度器与完整论文实验NO-GO。BF16连续布局四步控制通过只定位旧失败，不进入主性能。Mac无已验收执行栈，没有手机/Metal功耗数据。独立小模型、量化Full/Narrow和完整serving基线仍缺，不能作最终优越性宣称。','',
 'performance-v1含诊断驻留而主动停止，原始partial保留；v2移除该问题并加全部缓存门禁。五份memory-*是短独立进程复查。私有provenance/seal、verification.json、failure-ledger-v1与三端SHA回执共同追溯，完整性PASS不代表D1可用性或D2失败门禁通过。','',
 '图表：figures/learning-curves.png与figures/quality-resource-boundary.png；精确指标与全部重复：analysis.json及私有results/phase3d。']
(Path(__file__).parent/'RESOURCE_PARETO.md').write_text('\n'.join(lines)+'\n')
