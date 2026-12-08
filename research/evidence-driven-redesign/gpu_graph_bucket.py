"""A2 remove host launch/allocation confound; Full gets same Graph optimization."""
import sys,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'research/phase3i'))
from icommon import *
from iruntime import *
from h_runtime import compact_build
from gpu_pilot import tm
sys.path.insert(0,str(ROOT/'research/phase3c'))
from efficiency import graph_gate

def main():
 signal.alarm(900);data='results/phase3i/data-v1/language-confirmation370.jsonl';extra=[str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.json')]+[data,'results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json','research/phase3c/efficiency.py'];cfg,out=init('results/private/evidence-driven-redesign/gpu-graph-v1',extra,spec={'phase':'evidence-driven-redesign','iteration':'A2 Graph/reuse','repeats':9});master=load_model('mamba2-130m').requires_grad_(False);model,compact,_,desc=compact_build(master,'sparfull-112');full=make_tiers(model);bucket=[]
 for t in compact:
  e=next(x for x in (16,32,64,96,128) if x>=t.d_state);n=t.share_q(nn.functional.pad(t.q,(0,e-t.d_state)).contiguous());n.__class__=StateTier;bucket.append(n)
 results=[];gates=[];guard=Guard()
 for batch in (1,16):
  ids=torch.tensor([rows(data)[0]['tokens'][:160]]*batch,device='cuda')
  for name,tiers in [('state-full',full),('H-workspace128',compact),('bucket-direct',bucket)]:
   guard.check();s=StateSession(tiers,batch);s.feed(model,ids[:,:128]);graph,static,output,cold,checks=graph_gate(model,s,ids[:,128:],32)
   def reset():
    for pair in s.cache.values():
     for t in pair:t.zero_()
    s.params.seqlen_offset=0;s.feed(model,ids[:,:128])
   def request(graph_mode,keep=False):
    reset();ys=[]
    for k in range(128,160):
     if graph_mode:static.copy_(ids[:,k:k+1]);graph.replay();v=output
     else:v=s.feed(model,ids[:,k:k+1])
     if keep:ys.append(v.clone())
    s.params.seqlen_offset=160
    return torch.cat(ys,1) if keep else None
   ref=request(False,True);cache=s.branch();got=request(True,True);cc=[compare(got,ref,TOL),*check_pairs(s,cache)];gates.append({'engine':name,'batch':batch,'pass':all(x['pass'] for x in cc),'checks':cc});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   request(True);times=[]
   for k in range(9):guard.check();_,seconds=tm(lambda:request(True));times.append(seconds)
   results.append({'engine':name,'batch':batch,'graph_request_seconds':times,'cache_bytes':cache_bytes(s),'graph_capture_seconds':cold,'scope':'Same optimization, reused cache,128prefill+32decode. Graph gate vs own accepted Eager. Diagnostic copies and graphs not deployment-residency qualification.'});write(out/'rows.json',results);del graph,static,output,cache;gc.collect();torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(x['pass'] for x in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(results)})
if __name__=='__main__':main()
