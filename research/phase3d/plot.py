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
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for batch,ax in zip((1,16),axes):
  names=sorted({v['strategy'] for v in r['performance']})
  for name in names:
   rows=[v for v in r['performance'] if v['batch']==batch and v['strategy']==name];row=min(rows,key=lambda v:v['request_ms']['mean'])
   resident=(row['weight_bytes']+row['packed_extra_bytes']+row['cache_bytes'])/2**30
   ax.scatter(row['request_ms']['mean'],row['quality_delta_nll']['mean'],c=[resident],vmin=0,vmax=max((v['weight_bytes']+v['packed_extra_bytes']+v['cache_bytes'])/2**30 for v in r['performance']),cmap='viridis');ax.annotate(name,(row['request_ms']['mean'],row['quality_delta_nll']['mean']),fontsize=7,xytext=(3,3),textcoords='offset points')
  ax.axhline(.1,color='gray',ls='--',lw=.8);ax.set(title=f'Static FP32, batch {batch}',xlabel='Measured prefix128 + decode128 (ms)',ylabel='Test delta NLL vs original Full')
 import matplotlib.colors as colors
 fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,max((v['weight_bytes']+v['packed_extra_bytes']+v['cache_bytes'])/2**30 for v in r['performance'])),cmap='viridis'),ax=axes,label='Weights + tier + active cache (GiB)',fraction=.03,pad=.06)
 fig.subplots_adjust(left=.07,right=.85,bottom=.15,wspace=.25);fig.savefig(out/'quality-resource-boundary.png',dpi=160);plt.close(fig)
