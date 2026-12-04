"""Render the descriptive pilot tables from verified raw-derived summaries."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research-redesign'
d=json.loads((OUT/'analysis.json').read_text())
text=['''# Phase 4R 小规模探索与证伪

本轮执行A预算位置、B共享状态诊断和C暂停状态成本三类试跑。它们用于淘汰弱候选，不能视为新方法的正式独立确认。FP32、batch1、A100、原IEEE/FP64累计补丁和原数值阈值；没有训练、没有开发恢复网络、没有进入完整论文实验。

## 样本、预算与正确性

每模型12篇过去看过的文档，前4篇探索排序，后8篇内部验证；512-token Full prefill、128-token gap、32-token恢复窗口，主要报告W8。两模型合计168条策略轨迹，统计单位仍各12篇，内部验证各8篇。不能把168当独立样本数。130M保留480/576个head，370M保留1296/1536个head；每模型七策略总head预算严格相等，分组约束保持。

固定Full初始状态用于诊断对照。可部署状态账本只计一份活跃+暂停分区，不保留额外完整历史checkpoint，不保存gap历史或重算。暂停head的Conv历史也暂停，语义同3B-0R physical路径，与旧逻辑窄持续更新全部Conv不同。本轮不能直接当作原H1的再次确认。

两模型首篇Gradient的分区/合并与前轮已验收紧凑路径按原阈值逐状态及logits交叉核查。精确存储方法按同一原生CUDA门槛检查；错误状态负对照检出。继承原native/packed门禁，没有重复全套旧A0。

## A 质量与预算位置

所有区间为文档配对、20,000次bootstrap的描述性95%区间，未做多重比较校正，不用于显著性确认。下表为内部验证均值。gap是缩宽期间损失，W8是恢复为Full后的损失；必须一起看。

|模型|策略|gap ΔNLL|恢复W8 ΔNLL|gap耗时相对Packed Full变化*|
|---|---|---:|---:|---:|''']
for model,v in d['models'].items():
    for name,p in v['policies'].items():
        text.append(f"|{model}|{name}|{p['gap_delta_nll']['mean']:+.4f}|{p['w8_delta_nll']['mean']:+.4f}|{-100*p['gap_speedup_fraction']['mean']:+.2f}%|")
text.append('''
*正值表示更慢；每文档每策略一次，顺序未随机化。这些小差异不能宣称真实加速，也不是完整端到端请求时间。预打包、分区/合并和额外tier另计。代理prefill hook含逐层GPU reduction及同步，其额外成本没有单独测量，不能当免费。

![相同head预算下的质量取舍](figures/allocation-quality.png)

探索四篇按预定gap+W8准则选出的固定策略，与事后每篇Oracle分开：

|模型|探索选择，内部验证未再调|内部验证gap ΔNLL|W8 ΔNLL|事后Oracle gap / W8|
|---|---|---:|---:|---:|''')
for model,v in d['models'].items():
    p=v['policies'][v['discovery_selected']];o=v['oracle']
    text.append(f"|{model}|{v['discovery_selected']}|{p['gap_delta_nll']['mean']:+.4f}|{p['w8_delta_nll']['mean']:+.4f}|{sum(x['gap_delta'] for x in o)/8:+.4f} / {sum(x['w8_delta'] for x in o)/8:+.4f}|")
text.append('''
事后Oracle使用未来标签，属于诊断上界；即便它好，也没有证明可在线预测。完整描述区间、配对差异、单篇Oracle选择与几何统计在analysis.json。

这个Oracle相对Gradient在130M的gap/W8正向损失约下降27%/29%，370M约24%/34%。它说明“预算放哪里”仍有质量空间；但当前prefill范数代理没有找到它，实际GPU时间也没有省出来。因此只保留这一科学问题，淘汰当前代理实现，不把Oracle当作部署方法。

## B 同名head是否是同一记忆

Full-active Oracle替换所有被保留head的SSM和对应x-Conv；Full-paused Oracle替换暂停head的两部分。共享B/C卷积历史仍来自实际路径，因此二者不是“完整Full状态Oracle”。它们不相加，方向不同、读出与后续递归非线性耦合。负数表示该Oracle改善未来质量。

|模型|分配|活跃head平均相对L2的样本中位数|Full-active − Natural W8 [95%CI]|Full-paused − Natural W8 [95%CI]|
|---|---|---:|---|---|''')
for model,v in d['models'].items():
    for name,g in v['geometry'].items():
        def label(x):
            c=x['oracle_minus_natural_w8'];return f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
        text.append(f"|{model}|{name}|{g['active']['median_state_relative_l2']:.4f}|{label(g['active'])}|{label(g['paused'])}|")
text.append('''
尾部缩宽时，上游未改变层的活跃SSM相对误差在两模型都为0；与全层Gradient形成受控边界。几何范数并不能替代任务损失，具体探索相关系数在analysis.json，样本太小不能当风险预测器。该实验未训练任何兼容约束，也未执行协议候选中的额外首/尾组Oracle矩阵，避免扩大无部署收益的诊断。

## C 实际驻留与普通恢复强基线

实际分配16份相同历史会话状态，是受控张量驻留测试，不能当服务吞吐或不同会话共享收益。GPU池增量包含Conv+SSM，固定模型及诊断基线保持一致。CPU池实际创建16副本；CPU RSS、locked-page峰值未测。INT8只实际编码一个checkpoint，16会话量化容量不能冒充实测。

|模型|每会话Full状态MiB|16份GPU池实测增量MiB|16份CPU池GPU增量bytes|16份CPU张量MiB|单份INT8+scale+Conv MiB|原参数 / 额外Packed Full tier MiB|
|---|---:|---:|---:|---:|---:|---:|''')
for model,v in d['models'].items():
    s=v['storage'];r=s['residency'];M=1024**2
    text.append(f"|{model}|{s['state_bytes']/M:.3f}|{r['gpu_16']['measured_allocated_delta']/M:.3f}|{r['cpu_16_measured_gpu_delta']}|{r['cpu_16_host_bytes']/M:.3f}|{s['quantized_host_bytes']/M:.3f}|{s['original_parameter_bytes']/M:.1f} / {s['extra_packed_tier_bytes']/M:.1f}|")
text.append('''
CPU池的GPU增量为零不代表整个进程GPU占用为零：模型、控制参考与临时物化仍在。原权重与额外packed tier是单模型共享成本，没有乘以会话数。A的active+dormant含索引总量仍约等于Full状态，不能以active变小宣称总状态下降。

额外Full packed副本约345/1209 MiB，甚至大于16份状态池约299/795 MiB；因此实现若为了多个宽度再加权重副本，可能抵消状态节省。本比较的各存储策略共用同一权重路径，该共享成本保持一致，不能将其隐藏或多算16次。

|模型|首次Full拷出+pin ms（一次观测）|INT8编码+拷出 ms（一次观测）|文件写入ms（缓冲写）|实际文件bytes|
|---|---:|---:|---:|---:|''')
for model,v in d['models'].items():
    s=v['storage']
    text.append(f"|{model}|{1000*s['cpu_offload_seconds']:.3f}|{1000*s['quantize_and_offload_seconds']:.3f}|{1000*s['file_write_seconds']:.3f}|{s['ssd_file_bytes']}|")
text.append('''
首次offload包含逐层同步、首次pinned分配等冷开销；只有一次编码观测，INT8稍后编码与它的初始化状态不同，不能据此说量化比FP32传输更快。总暂停恢复成本还要加下表热恢复；它们不能只算恢复端的1–3ms。文件写入没有fsync，不能作为稳定落盘延迟。

|模型|机制|恢复中位ms（三次热重复）|恢复W8 ΔNLL|W32 ΔNLL|峰值额外allocated MiB|
|---|---|---:|---:|---:|---:|''')
for model,v in d['models'].items():
    for name,s in v['storage']['methods'].items():
        text.append(f"|{model}|{name}|{s['median_restore_ms']:.3f}|{s['post_delta_nll_w8']:+.6f}|{s['post_delta_nll']:+.6f}|{max(t['peak_extra_bytes'] for t in s['timing'])/1024**2:.3f}|")
text.append('''
![恢复延迟](figures/restore-latency.png)

`gpu_resident_copy`计的是分支复制，不是已驻留会话零拷贝恢复的必要成本。`ssd_load`是保留的原字段名，实为DPC项目文件系统的热文件读取，不能叫本地冷SSD延迟。token-only从全部640个已知token重算；sparse_checkpoint保留512处干净Full状态并从128个token分块继续，仍然要存一份Full checkpoint。所有精确方法通过原容差，INT8是有损机制基线，单个输入的近零NLL变化不是无损保证。文件序列化字节、offload/量化编码时间和临时峰值在analysis.json；它们不包含真实服务排队/带宽竞争。

完整640-token prefill比128-token checkpoint续算更快是值得保留的工程反常：前者用packed prefill，后者复用通用BlockMixer索引路径，且批量形状/启动开销不同。它不说明少算token必然更慢，也不能据此否定最优checkpoint实现。当前现成token-only反而是更强的实测参考；后续必须把initial-state scan做同优化比较，不能给checkpoint机制设一个慢实现后宣称新方法赢了。

## 取舍、局限与证伪

* 当前prefill范数代理不具备进入新调度算法开发的证据。只改善恢复窗口而损害gap，不能算债务预防成功；不以相同head预算替代相同GPU预算。
* 活跃head的Full替换在部分条件下有收益，支持进一步询问历史兼容的必要条件；这不是兼容训练有效的证据。尾部反例需一并保留。
* 普通CPU offload、INT8和精确重算是很强的参考，冷状态迁移有明确GPU驻留收益，但其本身已有大量研究，不构成本项目的新系统算法。
* 没有新独立确认、自由生成、训练、不同架构、冷SSD、真实服务P95或最终端到端加速证据；旧H2确认未被本轮小样本替代。两模型和过去12篇文档的证据不能保证推广到训练过的弹性模型。

Phase4R交付完成；方法研究准备度为PARTIAL。机制兼容边界为CONDITIONAL GO，必要时的轻量历史兼容目标为CONDITIONAL GO，跨宽度合法共享为条件候选。原近似恢复器、当前范数调度器、通用新缓存策略与自投机变体均维持NO-GO。
''')
r=d['resources']
text.append(f"\n## 资源、来源与结束状态\n\n四组成功运行来源/seal核验全部PASS，无元数据告警；另保留一组导入失败日志。队列子进程墙钟{r['queue_seconds']:.3f}秒（约{r['queue_seconds']/60:.2f}分钟，含加载与CPU），成功作业{r['successful_seconds']:.3f}秒；已记录门禁等待{r['recorded_idle_wait_seconds']:.3f}秒，无争用退出。NVML单进程覆盖{r['single_process_nvml_covered_seconds']:.3f}秒，利用率积分估计活跃等效{r['estimated_active_equivalent_seconds']:.3f}秒，采样峰值{r['sampled_peak_gpu_mib']:.0f}MiB。积分估计不是CUDA kernel精确计时，也不是完整计费时长。预算低于12GPU小时。全部队列及遥测结束，本轮未push，等待审核。\n")
(OUT/'PILOT_RESULTS.md').write_text('\n'.join(text)+'\n')
print(OUT/'PILOT_RESULTS.md')
