"""Scientific figures from sealed actual H aggregates, never projected results."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];DEST=ROOT/'research/phase3h'
def main():
 source=DEST/'analysis.json';a=json.loads(source.read_text());figs=DEST/'figures';figs.mkdir(exist_ok=True);manifest={};plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 st=a['static'];names=[n for n in ('full','ghost2-112','bass-112','sparr-112','sparfull-112') if n in st];layout={r['candidate']:r for r in json.loads((ROOT/'results/phase3h/confirmation-static-v1/layouts.json').read_text())};fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
 for i,n in enumerate(names):
  e=st[n]['delta_nll_full'];x=layout[n]['cache_bytes_batch1']/2**20;color=plt.cm.tab10(i);axs[0].errorbar(x,e['mean'],yerr=[[e['mean']-e['ci'][0]],[e['ci'][1]-e['mean']]],fmt='o',color=color,label=n);axs[0].annotate(n,(x,e['mean']),xytext=(5,7+i*7),textcoords='offset points',fontsize=8)
  for j,t in enumerate(('color','digit','direction')):
   m=st[n]['memory'][t]['delta_accuracy'];xx=j+(i-2)*.12;axs[1].errorbar(xx,100*m['mean'],yerr=[[100*(m['mean']-m['ci'][0])],[100*(m['ci'][1]-m['mean'])]],fmt='o',color=color)
 axs[0].axhline(.1,color='gray',ls='--');axs[0].set(xlabel='Actual persistent Conv + SSM cache (MiB / batch1)',ylabel='Natural-language delta NLL',title='Fixed strong baselines, independent H inputs');axs[1].axhline(-5,color='gray',ls='--');axs[1].set(xticks=range(3),xticklabels=['Color','Digit','Direction'],ylabel='Accuracy difference from Full (pp)',title='Simultaneous one-sided bounds; paired families');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3);p=figs/'compact_function.png';fig.savefig(p,dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
 for ax,(model,d) in zip(axs,a['dynamic'].items()):
  cases=d.get('cases',{});order=[n for n in ('head-joint','stateonly-joint','head-gradient','stateonly-gradient','bass96','coordinate96','full-noD','joint-selectedD','joint-selectednorm') if n in cases]
  for j,n in enumerate(order):
   e=cases[n]['strategies']['local_exact'].get('8')
   if e:ax.errorbar(e['mean'],j,xerr=[[e['mean']-e['ci'][0]],[e['ci'][1]-e['mean']]],fmt='o',color=plt.cm.tab10(j%10))
  ax.axvline(0,color='gray',lw=.8);ax.set(yticks=range(len(order)),yticklabels=order,xlabel='W8 Local - Full delta NLL',title=model);ax.invert_yaxis()
 fig.suptitle('Matched history: recurrence capacity and instantaneous path controls');p=figs/'computation_memory.png';fig.savefig(p,dpi=180);plt.close(fig)
 h=a.get('history',{});fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained');methods=['zero_natural','decay_dormant','local_exact','full_gap_recompute']
 for ax,task in zip(axs,('color','digit','direction')):
  mat=np.full((3,4),np.nan)
  for i,place in enumerate(('prefix','gap','both')):
   for j,m in enumerate(methods):
    cell=next((r for r in h.get('cells',[]) if r['task']==task and r['placement']==place and r['query']=='after' and r['strategy']==m),None)
    if cell and not cell['status'].startswith('BLOCKED'):mat[i,j]=100*cell['delta_accuracy']['mean']
  im=ax.imshow(mat,vmin=-50,vmax=50,cmap='coolwarm');ax.set(xticks=range(4),xticklabels=['Zero','Decay','Local','Recompute'],yticks=range(3),yticklabels=['Prefix fact','Gap fact','Both'],title=task)
  for i in range(3):
   for j in range(4):ax.text(j,i,'BLOCKED' if np.isnan(mat[i,j]) else f'{mat[i,j]:+.1f}',ha='center',va='center',fontsize=8)
 fig.colorbar(im,ax=axs,label='Accuracy difference from Full (pp)',shrink=.8);fig.suptitle('Restored query width; same paired families within each primary cell');p=figs/'prefix_gap.png';fig.savefig(p,dpi=180);plt.close(fig)
 for p in figs.glob('*.png'):manifest[p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 (DEST/'figure_manifest.json').write_text(json.dumps({'analysis_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib_version':matplotlib.__version__,'numpy_version':np.__version__,'render_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'files':manifest,'scope':'Actual sealed statistics; cache x axis excludes model/Q/workspace and is not a latency claim. Blocked cells are not plotted as valid effects.'},indent=2)+'\n')
if __name__=='__main__':main()
