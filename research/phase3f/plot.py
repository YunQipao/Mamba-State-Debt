"""Static scientific figures from sealed analysis; no model rerun or selection."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;r=json.loads((HERE/'analysis.json').read_text());out=HERE/'figures';out.mkdir(exist_ok=True);plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False});files=[]
def save(n):
 plt.savefig(out/n,dpi=170,bbox_inches='tight');plt.close();files.append(n)
q=r['confirmation'];names=['full','gradient','joint','anchor','train-A-gradient-lm','train-B-joint-lm','train-C-gradient-memory','train-D-joint-memory','train-anchor-lm','train-anchor-memory','train-gradient-staged','train-full-lm','train-full-memory'];names=[n for n in names if n in q];labels={'full':'Full','gradient':'Grad','joint':'Joint','anchor':'Anchor','train-A-gradient-lm':'A: Grad LM','train-B-joint-lm':'B: Joint LM','train-C-gradient-memory':'C: Grad mix','train-D-joint-memory':'D: Joint mix','train-anchor-lm':'Anchor LM','train-anchor-memory':'Anchor mix','train-gradient-staged':'Grad staged','train-full-lm':'Full LM','train-full-memory':'Full mix'}
fig,ax=plt.subplots(1,2,figsize=(13,5))
for j,task in enumerate(('color','digit')):
 for i,n in enumerate(names):
  x=q[n]['delta_nll_full']['mean'];y=q[n]['memory'][task]['128']['accuracy']['mean']*100;ax[j].scatter(x,y,color=plt.cm.tab20(i),label=labels[n],s=50 if n!='full' else 100,marker='*' if n=='full' else 'o')
 ax[j].axvline(.1,c='black',ls='--',lw=1);ax[j].axhline(q['full']['memory'][task]['128']['accuracy']['mean']*100-5,c='gray',ls=':',lw=1);ax[j].set(xlabel='NLL minus original Full (nats/token)',ylabel='Unrestricted next-answer accuracy (%)',title=task+' retrieval, inserted128');ax[j].grid(alpha=.2)
ax[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);fig.suptitle('Independent F confirmation:64 documents /128 paired families per task; means are not acceptance CIs');save('quality_boundary.png')
fig,axs=plt.subplots(1,3,figsize=(13,4));pairs=r['comparisons'];x=np.arange(len(pairs));plabels=['B minus A','C minus A','D minus C'][:len(pairs)]
for ax,key,scale,title in zip(axs,['nll_delta','color_accuracy_delta','digit_accuracy_delta'],[1,100,100],['Language NLL difference','Color accuracy difference (pp)','Digit accuracy difference (pp)']):
 vals=[v[key]['mean']*scale for v in pairs];lo=[v[key]['ci'][0]*scale for v in pairs];hi=[v[key]['ci'][1]*scale for v in pairs];ax.errorbar(x,vals,yerr=[np.array(vals)-lo,np.array(hi)-vals],fmt='o',capsize=4);ax.axhline(0,c='gray',ls='--');ax.set_xticks(x,plabels);ax.set_title(title);ax.grid(alpha=.2)
fig.suptitle('Frozen9-comparison Bonferroni paired bootstrap; document/family units, one training seed');save('paired_training_effects.png')
fig,axs=plt.subplots(1,2,figsize=(12,4))
for n in r.get('training',{}):
 p=ROOT/'results/phase3f'/n/'validation.json'
 if not p.exists():continue
 v=json.loads(p.read_text());label=labels.get(n,n)
 for ax,key in zip(axs,['language_nll','query_nll']):ax.plot([z['step'] for z in v],[z[key] for z in v],label=label)
axs[0].set_title('Natural validation NLL (selection criterion)');axs[1].set_title('Color query validation NLL (logged only)')
for ax in axs:ax.set_xlabel('Update');ax.grid(alpha=.2)
axs[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);fig.suptitle('Fixed262144 predicted-token budget; LM/mixed/staged natural exposure differs and is charged');save('validation_curves.png')
if r.get('multi_axis_discovery'):
 mq=r['multi_axis_discovery'];g={v['model']:v for v in r['multi_axis_gates'] if v['pass']};fig,axs=plt.subplots(1,2,figsize=(13,4))
 for n,v in mq.items():
  for ax,key in zip(axs,['cache_bytes','parameter_bytes']):
   bytecount=g[n].get('all_resident_parameter_buffer_bytes',g[n]['parameter_bytes']) if key=='parameter_bytes' else g[n][key];ax.scatter(bytecount/2**20,v['nll']['mean'],label=n)
 for ax,title in zip(axs,['Actual active cache MiB','All resident model weight/buffer MiB']):ax.set(xlabel=title,ylabel='Discovery NLL');ax.grid(alpha=.2)
 axs[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);fig.suptitle('Axis discovery only:8 natural documents /16 families; balanced path retains additional full/packed buffers');save('multi_axis_frontier.png')
if r.get('execution'):
 fig,ax=plt.subplots(figsize=(9,5))
 for e in r['execution']:
  if 'peak_allocated_bytes' not in e:continue
  x=e['peak_allocated_bytes']/2**30;y=e['graph_request_ms']['mean'];label=f"{e['engine']} H{e['heads']}";ax.scatter(x,y,s=65);ax.annotate(label,(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
 ax.set(xlabel='Actual peak allocated GPU memory (GiB)',ylabel='128prefill +128decode request ms',title='Matched original Gradient weights, FP32 batch16 CUDA Graph\nUntrained timing tradeoff; not quality-qualified deployment');ax.grid(alpha=.2);save('execution_frontier.png')
if r.get('causal'):
 fig,axs=plt.subplots(2,2,figsize=(12,7),sharex=True);xx=np.arange(3)
 for row,task in enumerate(('color','digit')):
  for col,role in enumerate(('storage','readout')):
   ax=axs[row,col]
   for offset,group in [(-.12,'query-high'),(.12,'language-high')]:
    vals=[];low=[];high=[]
    for layer in (0,12,23):
     v=next(v for v in r['causal'] if v['task']==task and v['role']==role and v['layer']==layer and v['group']==group and v['boundary']==('prequery' if role=='storage' else 'query') and v['component']==('ssm' if role=='storage' else 'postnorm-head'))['probability_gain'];vals.append(v['mean']);low.append(v['mean']-v['ci'][0]);high.append(v['ci'][1]-v['mean'])
    ax.errorbar(xx+offset,vals,yerr=[low,high],fmt='o',capsize=3,label=group)
   ax.axhline(0,c='gray',ls='--');ax.set_xticks(xx,['L0','L12','L23']);ax.set_title(task+': '+('prequery SSM patch (16384 values)' if role=='storage' else 'query Head readout patch (128 values)'));ax.set_ylabel('Clean-target probability gain');ax.grid(alpha=.2)
 axs[0,1].legend();fig.subplots_adjust(hspace=.48,top=.88);fig.suptitle('Oracle causal discovery: valid pairs '+str(r['causal_acceptance'].get('valid_pairs_by_task',{}))+'; distinct budgets, descriptive intervals');save('causal_roles.png')
manifest={'source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'analysis_sha256':hashlib.sha256((HERE/'analysis.json').read_bytes()).hexdigest(),'numpy':np.__version__,'matplotlib':matplotlib.__version__,'files':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in files}};(HERE/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('figures',len(files))
