"""Export exploratory scientific figures; English labels avoid font substitution."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]/'research-redesign'
data=json.loads((ROOT/'analysis.json').read_text())['models']
out=ROOT/'figures';out.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,(model,values) in zip(axes,data.items()):
    for name,p in values['policies'].items():
        x=p['gap_delta_nll'];y=p['w8_delta_nll']
        ax.errorbar(x['mean'],y['mean'],
                    xerr=[[x['mean']-x['ci95'][0]],[x['ci95'][1]-x['mean']]],
                    yerr=[[y['mean']-y['ci95'][0]],[y['ci95'][1]-y['mean']]],fmt='o',alpha=.65,capsize=2)
        offsets={'middle':(-12,18),'anchor':(-10,-18),'gradient':(10,-10),'prefix_proxy':(8,8)}
        ax.annotate(name,(x['mean'],y['mean']),xytext=offsets.get(name,(5,4)),textcoords='offset points',fontsize=8)
    ax.scatter([0],[0],marker='*',c='black');ax.annotate('Packed Full',(0,0),fontsize=8)
    ax.set(title='Mamba2-'+model,xlabel='Gap delta NLL (128 tokens)',ylabel='Recovery delta NLL (W8)')
    ax.grid(alpha=.2)
fig.suptitle('Same head budget: internal holdout n=8, descriptive 95% CI')
fig.savefig(out/'allocation-quality.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,(model,values) in zip(axes,data.items()):
    methods=values['storage']['methods']
    names=list(methods);times=[methods[n]['median_restore_ms'] for n in names]
    labels={'ssd_load':'warm DPC file','gpu_resident_copy':'GPU branch copy','cpu_offload':'CPU to GPU',
            'int8_state':'INT8 restore','tokens_only':'640-token prefill','sparse_checkpoint':'CP + 128-token scan'}
    ax.barh([labels[n] for n in names],times)
    ax.set(xscale='log',xlabel='Restore latency, ms (log scale)',title='Mamba2-'+model)
    ax.set_xlim(min(times)*.6,max(times)*1.7)
    for i,t in enumerate(times):ax.text(t*1.04,i,f'{t:.2f}',va='center',fontsize=8)
    ax.grid(axis='x',alpha=.2)
fig.suptitle('Resume only: 3 warm repeats, one input; encoding/offload costs in report')
fig.savefig(out/'restore-latency.png',dpi=180);plt.close(fig)
print(out)
