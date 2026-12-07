"""Standalone scientific figures from sealed paired analysis, no model execution."""
import json,hashlib,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
 a=json.loads((ROOT/'research/phase3g/analysis.json').read_text());dest=ROOT/'research/phase3g/figures';dest.mkdir(exist_ok=True)
 plt.rcParams.update({'font.size':10,'figure.dpi':150})
 st=a.get('static_confirmation',{});names=[n for n in ('ghost2-96','bass-96','spar-64','sparr-64','ghost2-112','bass-112','sparr-112','sparfull-112','gradient-18','joint-18','gradient-21') if n in st]
 if names:
  fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');pos=np.arange(len(names))
  for k,n in enumerate(names):
   e=st[n]['delta_nll_full'];ax[0].errorbar(e['mean'],k,xerr=np.array([[e['mean']-e['ci'][0]],[e['ci'][1]-e['mean']]]),fmt='o',color='C0')
   for j,t in enumerate(('color','digit','direction')):
    e=st[n]['memory'][t]['accuracy_delta_full'];ax[1].errorbar(e['mean']*100,k+(j-1)*.18,xerr=np.array([[e['mean']-e['ci'][0]],[e['ci'][1]-e['mean']]])*100,fmt='o',color=f'C{j}',label=t if k==0 else None)
  ax[0].axvline(.1,color='red',ls='--',label='language limit');ax[1].axvline(-5,color='red',ls='--',label='recall limit')
  for x in ax:x.set_yticks(pos,names);x.invert_yaxis();x.grid(axis='x',alpha=.2)
  ax[0].set_xlabel('NLL delta vs Full (nats/token)');ax[1].set_xlabel('Recall delta vs Full (percentage points)');ax[0].legend();ax[1].legend();fig.suptitle('Independent 130M confirmation; simultaneous one-sided bounds');fig.savefig(dest/'static_boundary.png');plt.close(fig)
 dyn=a['dynamic'].get('confirmation-dynamic-v1')
 if dyn:
  fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
  for case in ('bass96-all','coordinate96-all','head-gradient18','head-joint18'):
   for strategy,style in [('local_exact','-'),('zero_natural','--')]:
    p=sorted([r for r in dyn['curves'] if r['case']==case and r['gap']==128 and r['strategy']==strategy],key=lambda r:r['window']);ax[0].plot([r['window'] for r in p],[r['delta_nll']['mean'] for r in p],style,marker='o',label=case+' / '+strategy)
  ax[0].set_xscale('log',base=2);ax[0].axhline(.02,color='grey',ls=':');ax[0].set_xlabel('Cumulative recovery window (tokens)');ax[0].set_ylabel('Continuation delta NLL');ax[0].legend(fontsize=6)
  for i,r in enumerate(dyn['contrasts']):
   if 'effect' not in r:continue
   e=r['effect'];ax[1].errorbar(e['mean'],i,xerr=np.array([[e['mean']-e['ci'][0]],[e['ci'][1]-e['mean']]]),fmt='o')
  ax[1].set_yticks(range(4),[r['contrast'] for r in dyn['contrasts']],fontsize=8);ax[1].axvline(0,color='grey');ax[1].set_xlabel('W8 paired effect (nats/token), family-wise95% bounds');fig.suptitle('Fixed-token rank96 / gap128; local and counterfactual histories differ');fig.savefig(dest/'dynamic_debt.png');plt.close(fig)
 mem=a['memory_dynamic'].get('confirmation-memory-v1')
 if mem:
  fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
  for ax,task in zip(axes,('color','direction')):
   cells=[r for r in mem['cells'] if r['task']==task and r['strategy'] in ('zero_natural','local_exact','full_gap_recompute')];labels=[r['case']+' / '+r['strategy'] for r in cells];ax.barh(labels,[(r['correct']-r['full_correct'])/r['rows']*100 for r in cells]);ax.axvline(-5,color='red',ls='--');ax.set_title(task+('\nBLOCKED; diagnostic only' if any(r.get('status')=='BLOCKED' for r in cells) else '\nnumeric-accepted families'),fontsize=12);ax.set_xlabel('Recall delta vs same-input Full (pp)');ax.tick_params(axis='y',labelsize=7)
  fig.suptitle('Facts written during reduced state; query after full-rank return');fig.savefig(dest/'memory_history.png');plt.close(fig)
 gates={r['model']:r for r in a.get('static_confirmation_gates',[])}
 if gates:
  fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
  for j,name in enumerate(('full','ghost2-96','bass-96','ghost2-112','bass-112','sparfull-112','joint-18','gradient-21')):
   if name not in gates:continue
   g=gates[name];ax.scatter(g['all_model_and_tier_storage_bytes']/2**20,g['cache_bytes']/2**20);ax.annotate(name,(g['all_model_and_tier_storage_bytes']/2**20,g['cache_bytes']/2**20),xytext=(4,(-1)**j*(8+j%3*7)),textcoords='offset points',fontsize=8)
  ax.set_xlabel('Model + tier unique tensor storage (MiB; excludes caches)');ax.set_ylabel('Actual Conv + SSM cache (MiB), batch1');ax.set_title('Resource coordinates, not a quality-qualified Pareto frontier');ax.grid(alpha=.2);ax.margins(x=.18);fig.savefig(dest/'resource_coordinates.png');plt.close(fig)
 hc=a.get('head_axis_control',{}).get('curves',[])
 if hc:
  fig,ax=plt.subplots(figsize=(8,4),layout='constrained');labels=[];values=[]
  for name in ('bass96-all','head-joint18'):
   pp=[r for r in a['dynamic'].get('dynamic-weighted-pilot-v1',{}).get('curves',[]) if r['case']==name and r['strategy']=='local_exact' and r['gap']==128 and r['window']==8]
   if pp:labels.append(name);values.append(pp[0]['delta_nll']['mean'])
  pp=[r for r in hc if r['strategy']=='local_exact' and r['window']==8]
  if pp:labels.append('Head-state-only Joint18');values.append(pp[0]['mean_delta_nll'])
  ax.bar(labels,values);ax.axhline(0,color='grey');ax.set_ylabel('W8 Local minus Full NLL (nats/token)');ax.set_title('Four already-viewed discovery documents; post-hoc confound control');fig.savefig(dest/'head_axis_control.png');plt.close(fig)
 if a.get('execution'):
  fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
  for ax,batch in zip(axes,(1,16,32)):
   for e in a['execution']:
    s=e['summary'];m=e['modes']['graph']
    if s['batch']==batch:ax.scatter(s['cache_bytes']/2**20,m['request_seconds']['mean']*1000,label=s['engine'])
   ax.set_title(f'batch{batch}');ax.set_xlabel('Actual Conv + SSM cache (MiB)');ax.set_ylabel('Whole128+128 request (ms), warm Graph');ax.legend(fontsize=6)
  fig.savefig(dest/'resource_frontier.png');plt.close(fig)
 manifest={'git_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'analysis_sha256':hashlib.sha256((ROOT/'research/phase3g/analysis.json').read_bytes()).hexdigest(),'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'files':{p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in dest.glob('*.png')}};(dest.parent/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('Scientific figures written:',*[p.name for p in dest.glob('*.png')])
if __name__=='__main__':main()
