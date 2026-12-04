"""Standalone descriptive scientific figures from analysis.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/phase3c'
r=json.loads((OUT/'analysis.json').read_text());dest=OUT/'figures';dest.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for a,(m,v) in zip(ax,r['models'].items()):
 for f,c in [(1.,'#24364b'),(.83,'#dc8a29'),(.5,'#007f88')]:
  rows=[x for x in v['efficiency'] if x['dtype']=='torch.float32' and x['width']==f]
  y=[x['timing']['packed']['modes']['graph']['median_ms'] for x in rows]
  low=[a-x['timing']['packed']['modes']['graph']['min_ms'] for a,x in zip(y,rows)]
  high=[x['timing']['packed']['modes']['graph']['max_ms']-a for a,x in zip(y,rows)]
  a.errorbar([1,4,16,32],y,yerr=[low,high],marker='o',color=c,capsize=3,label=f'width {f:g}')
 a.set(xlabel='Batch',ylabel='Milliseconds per decode step',title=f'Mamba2-{m}: equally graphed FP32',xticks=[1,4,16,32]);a.grid(alpha=.15);a.legend()
fig.suptitle('Static physical tiers; bars = min/max of 5 temporal repeats (not CI)',fontsize=11)
fig.savefig(dest/'graph-boundary.png',dpi=180);plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
colors=['#24364b','#dc8a29','#007f88']
for a,(m,v) in zip(ax,r['models'].items()):
 p=v['dynamic']['policies'];names=['full','natural','recompute']
 y=[p[n]['hot_gap_post_median_ms'] for n in names]
 a.bar(names,y,color=colors,yerr=[[v-p[n]['range_ms'][0] for v,n in zip(y,names)],[p[n]['range_ms'][1]-v for v,n in zip(y,names)]],capsize=3)
 a.set(title=f'Mamba2-{m}, FP32 batch16',ylabel='Hot gap + post request stage (ms)');a.grid(axis='y',alpha=.15)
 for i,n in enumerate(names):
  text='Full' if n=='full' else f"gap dNLL={v['dynamic']['quality_first_document'][n]['gap_delta_nll']:.2f}"
  a.text(i,p[n]['hot_gap_post_median_ms'],text,ha='center',va='bottom',fontsize=9)
fig.suptitle('128 narrow steps + 32 full steps; recovery cannot repair gap outputs\nQuality: one old document; timing: 5 repeats, min/max bars',fontsize=10)
fig.savefig(dest/'dynamic-cost-quality.png',dpi=180);plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for a,(m,v) in zip(ax,r['models'].items()):
 s=v['suffix'];names=['natural','local','suffix_exact','full_gap']
 x=[0.,None,s['median_restore_ms']['suffix'],s['median_restore_ms']['full_gap']]
 # Local replay has no equally optimized timing counterpart; plot exact/natural only.
 for n,j,c in [('natural',0,'#dc8a29'),('suffix_exact',2,'#007f88'),('full_gap',3,'#24364b')]:
  y=s[n]['delta_w8'];lo,hi=y['ci95_unadjusted'];a.errorbar(x[j],y['mean'],yerr=[[y['mean']-lo],[hi-y['mean']]],fmt='o',color=c,capsize=3,label=n)
 a.axhline(0,color='gray',lw=.8);a.set(title=f'Mamba2-{m}, protected-prefix suffix',xlabel='Recovery-only median time (ms)',ylabel='W8 dNLL vs Full');a.legend(fontsize=8);a.grid(alpha=.15)
fig.suptitle('8 old documents; unadjusted document bootstrap\nRecovery-only x excludes boundary recording',fontsize=10)
fig.savefig(dest/'suffix-cost-quality.png',dpi=180);plt.close(fig)
