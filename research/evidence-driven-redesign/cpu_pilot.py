"""CPU-only mathematical/representation prototypes; never a CUDA/LLM benchmark."""
import ast,hashlib,json,platform,re,subprocess,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def check(a,b):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64);rel=float(np.linalg.norm(d)/max(np.linalg.norm(b),1e-30));err=float(abs(d).max());return {'relative_l2':rel,'max_abs':err,'pass':bool(rel<=2e-5 and np.all(abs(d)<=.002+.0002*abs(b)))}
def timed(fn,n=7):
 fn();values=[]
 for _ in range(n):
  t=time.perf_counter();fn();values.append(time.perf_counter()-t)
 return {'median_seconds':float(np.median(values)),'repeats':n,'samples':values}
def materialize(s,a,u,v):return s*a[:,None,None]+np.einsum('hpl,hln->hpn',u,v,optimize=False)
def main():
 out=ROOT/'results/private/evidence-driven-redesign/cpu-pilot-v1';out.mkdir(exist_ok=False);rng=np.random.default_rng(12082026);h,p,n=24,64,128;root=rng.normal(0,.1,(h,p,n)).astype('float32');dense_bytes=root.nbytes;conv_bytes=(1536+256)*4*4;records=[];guards=[]
 for length in (4,16,32,64,128,512):
  x=rng.normal(0,.1,(length,h,p)).astype('float32');b=rng.normal(0,.1,(length,h,n)).astype('float32');alpha=rng.uniform(.97,.999,(length,h)).astype('float32');weights=np.ones((length,h),dtype='float32');prod=np.ones(h,dtype='float32')
  for k in reversed(range(length)):weights[k]=prod;prod*=alpha[k]
  u=(x*weights[:,:,None]).transpose(1,2,0).copy();v=b.transpose(1,0,2).copy();ref=root.astype('float64')
  for k in range(length):ref=alpha[k,:,None,None].astype('float64')*ref+x[k].astype('float64')[:,:,None]*b[k].astype('float64')[:,None,:]
  got=materialize(root,prod,u,v);g=check(got,ref);assert g['pass'];wrong=materialize(root,prod,u,v[::-1].copy());bad=check(wrong,ref);assert not bad['pass'];guards.append({'length':length,'reference':g,'wrong_branch_rejected':not bad['pass']})
  # Allocation-owning arrays, not views into a hidden full-size backing buffer.
  packed=u.nbytes+v.nbytes+prod.nbytes;encode=timed(lambda:((x*weights[:,:,None]).transpose(1,2,0).copy(),b.transpose(1,0,2).copy()));restore=timed(lambda:materialize(root,prod,u,v));copy=timed(lambda:root.copy());logs=x.nbytes+b.nbytes+alpha.nbytes
  for forks in (4,16,64):
   dense=forks*(dense_bytes+conv_bytes);fact=dense_bytes+conv_bytes+forks*(packed+conv_bytes);choice='factors' if fact<dense else 'dense_materialized';hybrid=min(fact,dense)
   records.append({'length':length,'forks':forks,'dense_without_retained_ancestor_bytes':dense,'factor_total_bytes':fact,'hybrid_persistent_bytes':hybrid,'hybrid_choice':choice,'factor_payload_bytes_per_branch':packed,'common_ancestor_bytes':dense_bytes+conv_bytes,'per_branch_conv_bytes':conv_bytes,'recorded_inputs_bytes_per_branch':logs,'representation_scope':'One local layer24Heads, actual factor array nbytes. Total includes common ancestor and all branch Conv; dense comparator releases ancestor. Pre-existing execution logs must be released after packing or added separately. Hybrid chooses dense only if all branches materialized, releasing ancestor.','build':encode,'restore':restore,'clone':copy,'construction_live_array_lower_bound_bytes':root.nbytes+x.nbytes+b.nbytes+alpha.nbytes+weights.nbytes+u.nbytes+v.nbytes+got.nbytes,'scope':'CPU synthetic fixed actual local inputs. No whole-model factorization, token replay latency, Agent traces, GPU or quality result.'})
 ranks=ast.literal_eval(re.search(r'sparfull-112实际秩：`(\[.*?\])`',(ROOT/'research/phase3h/COMPACT_STATE_VALIDATION.md').read_text()).group(1));bucket=[next(v for v in (16,32,64,96,128) if v>=r) for r in ranks];rounding=[]
 for r,e in zip(ranks,bucket):
  state=rng.normal(size=(h,p,r)).astype('float32');c=rng.normal(size=(h,r)).astype('float32');pad=np.pad(state,((0,0),(0,0),(0,e-r)));cp=np.pad(c,((0,0),(0,e-r)));a=np.einsum('hpn,hn->hp',state,c);z=np.einsum('hpn,hn->hp',pad,cp);g=check(z,a);assert g['pass'];rounding.append({'rank':r,'execution_rank':e,'check':g})
 report={'source_git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256(Path(__file__).with_name('PROTOCOL.md').read_bytes()).hexdigest(),'numpy':np.__version__,'platform':platform.platform(),'kind':'CPU_EXPLORATION_NOT_CUDA_NOT_MODEL_QUALITY','B':records,'gates':guards,'A':{'ranks':ranks,'execution_buckets':bucket,'persistent_sum':sum(ranks),'H_padding_execution_sum':24*128,'bucket_execution_sum':sum(bucket),'checks':rounding,'scope':'Zero-filled padding preserves readout math only; does not qualify CUDA scan/step or change Q. Bucket layout is existing hardware alignment, not new compression method.'},'gpu_worker_seconds':0};(out/'results.json').write_text(json.dumps(report,indent=2)+'\n');(out/'seal.json').write_text(json.dumps({'files':{'results.json':hashlib.sha256((out/'results.json').read_bytes()).hexdigest()}},indent=2)+'\n');print(json.dumps({'gate_count':len(guards)+len(rounding),'A_execution_sum':sum(bucket),'factor_16_16':[r for r in records if r['length']==16 and r['forks']==16][0]['factor_total_bytes']},indent=2))
if __name__=='__main__':main()
