"""Static scientific figures from actual sealed statistics, no model execution."""
import hashlib,json,os,subprocess
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/state-debt-phase3e-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;out=HERE/'figures';out.mkdir(exist_ok=True)
r=json.loads((HERE/'analysis.json').read_text());q=r['confirmation'];full=q['full']['recall']['128']['accuracy']['mean']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
sets=[ [('full','Full'),('gradient','Gradient'),('memory','Memory'),('joint','Joint'),('language_gate','Language gate'),('memory_anchor','Memory + Anchor'),('ghost_state106','State106 (different axis)')], [('full','Full'),('train-A-gradient-lm','A: Gradient + LM/KD'),('train-B-joint-lm','B: Joint + LM/KD'),('train-C-gradient-memory','C: Gradient + memory'),('train-D-joint-memory','D: Joint + memory'),('train-full-memory','Full + memory')]]
for ax,entries,title in zip(axes,sets,['Head480 candidates; Full / State106 are references','Fixed262,144-token LoRA comparison']):
 for j,(name,label) in enumerate(entries):
  x=q[name]['delta_nll_full']['mean'];y=100*q[name]['recall']['128']['accuracy']['mean'];ax.scatter(x,y,s=70,marker='D' if name=='ghost_state106' else 'o',label=label,zorder=3)
 ax.axvline(.1,c='black',ls='--',lw=1);ax.axhline(100*(full-.05),c='grey',ls=':',lw=1);ax.set(xlabel='NLL - original Full (nats/token)',ylabel='Unrestricted recall accuracy (%)',title=title,ylim=(0,103));ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.2)
fig.suptitle('Independent confirmation:28 documents /128 recall families, inserted128 distractor tokens')
fig.savefig(out/'quality_tradeoff.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True);names=['full','train-A-gradient-lm','train-B-joint-lm','train-C-gradient-memory','train-D-joint-memory','train-full-memory'];values=[100*q[n]['lambada']['correct']/64 for n in names];ax.bar(['Full','A:Grad LM','B:Joint LM','C:Grad memory','D:Joint memory','Full memory'],values,color=['grey','C0','C1','C2','C3','C4']);ax.set(ylabel='LAMBADA exact target-span accuracy (%)',title='Secondary transfer task:64 new documents; no multiplicity-corrected superiority claim',ylim=(0,100));ax.grid(axis='y',alpha=.2);fig.savefig(out/'functional_transfer.png');plt.close(fig)
maps=json.loads((ROOT/'results/phase3e/mappings-v2/mappings.json').read_text());fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
for ax,name in zip(axes,['language_gate','memory']):
 a=np.asarray([[(23-o.index(h))/23 for h in range(24)] for o in maps[name]['orders']]);im=ax.imshow(a,aspect='auto',cmap='viridis',vmin=0,vmax=1);ax.set(xlabel='Original Head ID',ylabel='Original layer ID',title=name+' actual retained-prefix ranking')
fig.colorbar(im,ax=axes,label='Within-layer rank (higher is retained first)',shrink=.8);fig.savefig(out/'importance_rankings.png');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
for ax,batch in zip(axes,[1,16]):
 for j,x in enumerate([p for p in r['performance'] if p['batch']==batch and p['mode']=='graph']):
  xx=x['peak_allocated_bytes']/2**30;yy=x['request_ms']['mean'];ax.scatter(xx,yy,s=65,label=f"{x['engine']} H{x['heads']}");ax.annotate(f"{x['engine']} H{x['heads']}",(xx,yy),xytext=(4,4+(j%2)*8),textcoords='offset points',fontsize=8)
 ax.set(xlabel='Measured peak allocated GPU memory (GiB)',ylabel='128-prefill +128-decode request (ms)',title=f'FP32 batch{batch}, equal CUDA Graph optimization');ax.grid(alpha=.2)
fig.suptitle('Static resource boundary: untrained mappings; narrow quality gates fail (not a deployment win)');fig.savefig(out/'resource_boundary.png');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
for name,x in r['training'].items():
 curve=json.loads((ROOT/'results/phase3e'/name/'validation.json').read_text());label=name.removeprefix('train-') if hasattr(name,'removeprefix') else name[6:]
 for ax,key in zip(axes,['language_nll','query_nll']):ax.plot([p['step'] for p in curve],[p[key] for p in curve],marker='.',label=label)
for ax,title in zip(axes,['Fresh short-article validation NLL','Fresh family answer validation NLL']):ax.set(xlabel='Update step',ylabel='NLL',title=title);ax.grid(alpha=.2)
axes[1].legend(fontsize=7);fig.suptitle('Validation curves only; checkpoint selection fixed before confirmation');fig.savefig(out/'training_curves.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True);windows=[1,8,32,128]
for j,(name,series) in enumerate(r['schedule'].items()):
 for key,style in [('A_minus_F','-'),('L_minus_F','--')]:ax.plot(windows,[series[str(w)][key]['mean'] for w in windows],style,marker='o',color=f'C{j}',label=name+' '+key)
ax.set(xscale='log',xlabel='Recovery window (tokens)',ylabel='Continuation delta NLL',title='Physical Full→Narrow→Full:8 discovery documents, same480-Head budget');ax.set_xticks(windows,labels=[str(w) for w in windows]);ax.axhline(0,c='grey',lw=1);ax.legend(fontsize=8);ax.grid(alpha=.2);fig.savefig(out/'trajectory_discovery.png');plt.close(fig)
manifest={'source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'analysis_sha256':hashlib.sha256((HERE/'analysis.json').read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'numpy':np.__version__,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')}}
(HERE/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Rendered',len(manifest['files']),'scientific figures')
