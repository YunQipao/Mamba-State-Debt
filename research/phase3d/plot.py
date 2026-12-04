"""Publication-independent pilot figures from actual paired analysis only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];out=Path(__file__).parent/'figures';out.mkdir(exist_ok=True)
r=json.loads((Path(__file__).parent/'analysis.json').read_text())
fig,ax=plt.subplots(figsize=(8,4))
for name,row in r['training'].items():
 curve=row['curve'];ax.plot([v['tokens']/1000 for v in curve],[v['validation_nll'] for v in curve],label=name,marker='.')
ax.set(xlabel='Training prediction tokens (thousands)',ylabel='Validation NLL (nats/token)',title='Fixed-budget physical-width quality compensation');ax.legend();fig.tight_layout();fig.savefig(out/'learning-curves.png',dpi=160);plt.close(fig)
if 'performance' in r:
 fig,axes=plt.subplots(1,2,figsize=(12.4,4.8))
 labels={'full':'Full','full-lm':'Full+LM','w50-ssm':'50%+SSM','w67-kd':'67%+KD','w83-kd':'83%+KD',
  'untrained-0.5':'50% raw','untrained-0.666667':'67% raw','untrained-0.833333':'83% raw'}
 maximum=max((v['weight_bytes']+v['packed_extra_bytes']+v['cache_bytes'])/2**30 for v in r['performance'])
 for batch,ax in zip((1,16),axes):
  names=sorted({v['strategy'] for v in r['performance']})
  for name in names:
   rows=[v for v in r['performance'] if v['batch']==batch and v['strategy']==name and v['mode']=='graph'];row=min(rows,key=lambda v:v['request_ms']['mean'])
   for point in rows:
    resident=(point['weight_bytes']+point['packed_extra_bytes']+point['cache_bytes'])/2**30
    ax.scatter(point['request_ms']['mean'],point['quality_delta_nll']['mean'],c=[resident],vmin=0,vmax=maximum,cmap='viridis',marker='o' if point['engine']=='native' else '^',s=38,edgecolors='white',linewidth=.4)
   offset=(4,-14) if name in ('full-lm','untrained-0.833333') else (4,6)
   ax.annotate(labels[name],(row['request_ms']['mean'],row['quality_delta_nll']['mean']),fontsize=8,xytext=offset,textcoords='offset points')
  ax.axhline(.1,color='gray',ls='--',lw=.8);ax.margins(x=.20,y=.12);ax.set(title=f'FP32, batch {batch}',xlabel='Measured prefix128 + decode128 (ms)',ylabel='Test delta NLL vs original Full')
 import matplotlib.colors as colors
 from matplotlib.lines import Line2D
 fig.subplots_adjust(left=.065,right=.87,bottom=.20,top=.87,wspace=.24);cax=fig.add_axes([.91,.20,.015,.67])
 fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,maximum),cmap='viridis'),cax=cax,label='Weights + tier + active cache (GiB)')
 fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color='gray',label='Native + Graph'),Line2D([0],[0],marker='^',ls='',color='gray',label='Packed + Graph')],loc='lower center',bbox_to_anchor=(.47,.015),ncol=2,frameon=False)
 fig.suptitle('Static deployment points; fastest request per checkpoint labelled',x=.47,y=.98,fontsize=11)
 fig.savefig(out/'quality-resource-boundary.png',dpi=160);plt.close(fig)
