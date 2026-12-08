"""Frozen document-level primary tests, including non-selected inputs and strong references."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from istats import boot,xarray,predict
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads((ROOT/p).read_text())
def verify(folder):
 p=ROOT/folder
 for n,m in json.loads((p/'seal.json').read_text())['files'].items():assert sha(p/n)==m['sha256'],n
def analyze(run,lock_path):
 verify(run);rr=read(run+'/rows.json');lock=read(lock_path);gates=read(run+'/gates.json');idx={(r['id'],r['case'],r['strategy']):r for r in rr};result=[]
 for pair in lock['pairs']:
  if 'a' not in pair:result.append(pair);continue
  a,b=pair['a'],pair['b'];ids=sorted({r['id'] for r in rr if all((r['id'],c,'local_exact') in idx for c in (a,b))});q={'family':pair['family'],'a':a,'b':b,'documents':len(ids),'requested':lock['requested_documents'],'same_cache':pair['same_actual_cache']}
  if len(ids)<.75*lock['requested_documents']:q['status']='BLOCKED_NUMERIC_COVERAGE';result.append(q);continue
  aa=[idx[d,a,'local_exact'] for d in ids];bb=[idx[d,b,'local_exact'] for d in ids];gd=np.asarray([x['gap_quality']['delta_nll']-y['gap_quality']['delta_nll'] for x,y in zip(aa,bb)]);gap=boot(gd,alpha=lock['main_alpha'],one=True);matched=gap['ci'][0]>=-.05 and gap['ci'][1]<=.05
  q.update(gap_match=gap,gap_match_pass=matched,per_document_abs_gap_over_015=int((abs(gd)>.15).sum()),windows={},gap_KL_difference=boot([x['gap_quality']['kl_full_candidate']-y['gap_quality']['kl_full_candidate'] for x,y in zip(aa,bb)],alpha=lock['main_alpha']),cache_bytes_a=sorted({r['active_cache_bytes'] for r in aa}),cache_bytes_b=sorted({r['active_cache_bytes'] for r in bb}))
  for strategy in ('local_exact','zero_natural'):
   q['windows'][strategy]={w:boot([idx[d,a,strategy]['windows'][w]['delta_nll']-idx[d,b,strategy]['windows'][w]['delta_nll'] for d in ids],alpha=lock['main_alpha']) for w in ('1','8','32','128')}
   for lo,hi in ((1,8),(8,32),(32,128)):
    q['windows'][strategy][f'{lo+1}-{hi}']=boot([(idx[d,a,strategy]['windows'][str(hi)]['delta_nll']*hi-idx[d,a,strategy]['windows'][str(lo)]['delta_nll']*lo-idx[d,b,strategy]['windows'][str(hi)]['delta_nll']*hi+idx[d,b,strategy]['windows'][str(lo)]['delta_nll']*lo)/(hi-lo) for d in ids],alpha=lock['main_alpha'])
  ci=q['windows']['local_exact']['8']['ci'];effect=ci[0]>.02 or ci[1]<-.02;q['status']='SUPPORTED_CONDITIONAL_MATCHED_EFFECT' if matched and effect else 'UNSUPPORTED_FUTURE_PRACTICAL_EFFECT' if matched else 'UNMATCHED_ON_CONFIRMATION';result.append(q)
 # No feature substitution: an independent-reference failure in any selected case blocks prediction.
 predlock=read('research/phase3i/PREDICTION_LOCK.json');bad=set(predlock.get('feature_reference_blocked_cases',[]))
 bad.update(g['case'] for g in gates if g['kind']=='feature_arithmetic' and not g['pass']);cases={c['id'] for c in lock['cases']};docs=sorted({r['id'] for r in rr if all((r['id'],c,'local_exact') in idx and idx[r['id'],c,'local_exact']['feature_gate_pass'] for c in cases)})
 prediction={'documents':len(docs),'configurations':sorted(cases),'blocked_cases':sorted(bad&cases),'scope':'Offline Oracle prediction of W8 L-F; documents, not condition rows, are independent.'}
 if not cases or bad&cases or len(docs)<.75*lock['requested_documents']:prediction['status']='BLOCKED'
 else:
  records=[idx[d,c,'local_exact'] for d in docs for c in sorted(cases)];ys=np.asarray([r['windows']['8']['delta_nll'] for r in records]);models=predlock['models'];pp={n:predict(m['model'],xarray(records,m['features'])) for n,m in models.items() if n!='configuration_mean'};pp['configuration_mean']=np.asarray([models['configuration_mean']['means'].get(r['case'],models['configuration_mean']['fallback']) for r in records]);assert all(np.isfinite(p).all() for p in pp.values());mse={n:((p-ys)**2).reshape(len(docs),len(cases)).mean(1) for n,p in pp.items()};prediction['RMSE']={n:float(np.sqrt(v.mean())) for n,v in mse.items()};rng=np.random.default_rng(1208109);draw=rng.integers(0,len(docs),(10000,len(docs)));improvements={}
  for n in ('observed','damage_oracle','state_oracle','configuration_mean'):
   gain=1-np.sqrt(mse['mechanistic_oracle'][draw].mean(1)/mse[n][draw].mean(1));point=1-np.sqrt(mse['mechanistic_oracle'].mean()/mse[n].mean());ci=np.quantile(gain,[.05/8,1-.05/8]);improvements[n]={'relative_RMSE_improvement':float(point),'ci':ci.tolist(),'pass':bool(point>=.05 and ci[0]>0)}
  prediction.update(improvements=improvements,status='SUPPORTED_INCREMENT' if all(r['pass'] for r in improvements.values()) else 'UNSUPPORTED_INCREMENT')
 return {'run':run,'source_seal_sha256':sha(ROOT/run/'seal.json'),'lock_sha256':sha(ROOT/lock_path),'primary':result,'prediction':prediction,'source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'analysis_source_sha256':sha(Path(__file__))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',default='results/phase3i/confirmation130-v1');p.add_argument('--lock',default='research/phase3i/CONFIRMATION_LOCK.json');p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;assert not out.exists();r=analyze(a.run,a.lock);out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
