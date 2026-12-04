"""Fixed two-tier graph requests. No recovery algorithm; all setup costs recorded."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from phase3a_dynamic import Session,make_plan,state_bytes
from phase3a_run import Guard
from phase3b0r_gate import setup,load,width_plan
from phase3b0r_packed import PackedSession,pack_model,narrow_cache,buffer_bytes
from phase3b0_run import CAL,TOL,measure
from review_provenance import capture,write,seal
from runtime import assert_close
from efficiency import copied,reset,call,graph_gate
from suffix import scanner

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3c/config.json').read_text());setup(cfg,a.model)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a),'batch':16,'width':.5},
 ['research/phase3c/config.json','research/phase3c/DYNAMIC_PROTOCOL.md',str(Path(__file__).relative_to(ROOT)),
 'research/phase3c/efficiency.py','research/phase3c/suffix.py',cfg['data'],CAL[a.model]],models=[a.model]))
 model,orders,docs=load(cfg,a.model);full=make_plan(model);guard=Guard()
 n,g,w=cfg['prefix'],cfg['gap'],cfg['post'];batch=16
 ids=torch.tensor([docs[i%len(docs)]['tokens'] for i in range(batch)],device='cuda')
 prefills=[]
 for _ in range(3):
  initial=Session(4096,full)
  _,t=measure(lambda:call(model,initial,ids[:,:n]));initial.params.seqlen_offset=n;prefills.append(t)
 initial_cache=copied(initial)
 def bind(tiers):
  for i,l in enumerate(model.backbone.layers):l.mixer.packed=tiers[i]
 _,packing_full=measure(lambda:pack_model(model,{}));full_bytes=buffer_bytes(model)
 full_tiers={i:l.mixer.packed for i,l in enumerate(model.backbone.layers)}
 fs=PackedSession(4096,full);fs.params.seqlen_offset=n;fs.params.key_value_memory_dict=copied(initial)
 fg,fi,fo,fc,fgate=graph_gate(model,fs,ids[:,n:n+4],4)
 _,sel=width_plan(model,orders,.5)
 _,packing_narrow=measure(lambda:pack_model(model,sel));narrow_bytes=buffer_bytes(model)
 narrow_tiers={i:l.mixer.packed for i,l in enumerate(model.backbone.layers)}
 ns=narrow_cache(model,initial)
 ng,ni,no,nc,ngate=graph_gate(model,ns,ids[:,n:n+4],4)
 def play(graph,token,out,sequence,collect=False):
  scores=[]
  for t in sequence.split(1,dim=1):
   token.copy_(t);graph.replay()
   if collect:scores.append(out[0,0].clone())
  return torch.stack(scores) if collect else None
 def split():
  for i,pair in ns.cache.items():
   for j,index in enumerate((narrow_tiers[i].conv_ids,narrow_tiers[i].head_ids)):
    pair[j].copy_(fs.cache[i][j].index_select(1,index))
 def join():
  for i,pair in fs.cache.items():
   for j,index in enumerate((narrow_tiers[i].conv_ids,narrow_tiers[i].head_ids)):
    pair[j].index_copy_(1,index,ns.cache[i][j])
 def request(policy,collect=False):
  reset(fs,initial_cache)
  cp=None;parts={}
  def run():
   nonlocal cp
   if policy=='full':return play(fg,fi,fo,ids[:,n:n+g+w],collect)
   if policy=='recompute':
    cp=Session(4096,full);cp.params.seqlen_offset=n
    _,parts['checkpoint']=measure(lambda:setattr(cp.params,'key_value_memory_dict',copied(fs)))
   log=None
   def transition():
    nonlocal log
    log=ids[:,n:n+g].clone();split()
   _,parts['record_and_downswitch']=measure(transition)
   before=play(ng,ni,no,ids[:,n:n+g],collect)
   if policy=='recompute':
    def recover():
     with scanner(model,full_tiers):call(model,cp,log)
     reset(fs,cp.cache)
    _,parts['recovery_and_upswitch']=measure(recover)
   else:
    _,parts['recovery_and_upswitch']=measure(join)
   after=play(fg,fi,fo,ids[:,n+g:n+g+w],collect)
   return torch.cat((before,after)) if collect else None
  value,time=measure(run)
  return value,time,parts
 # Independent packed eager natural trajectory and native full reference.
 bind(full_tiers);reset(fs,initial_cache)
 expected=Session(4096,full);expected.params.seqlen_offset=n;expected.params.key_value_memory_dict=copied(initial)
 for t in ids[:,n:n+g+w].split(1,dim=1):native_last=call(model,expected,t)
 reference,_,_=request('full',True)
 full_gate={'logits':assert_close(fo,native_last,TOL),'cache':[assert_close(t,expected.cache[i][k],TOL) for i,v in fs.cache.items() for k,t in enumerate(v)]}
 natural,_,_=request('natural',True)
 bind(narrow_tiers);reset(fs,initial_cache);split()
 for t in ids[:,n:n+g].split(1,dim=1):call(model,ns,t)
 join();bind(full_tiers)
 for t in ids[:,n+g:n+g+w].split(1,dim=1):eager_last=call(model,fs,t)
 natural_eager=copied(fs);request('natural')
 natural_gate={'logits':assert_close(fo,eager_last,TOL),'cache':[assert_close(t,natural_eager[i][k],TOL) for i,v in fs.cache.items() for k,t in enumerate(v)]}
 recovered,_,_=request('recompute',True)
 recovery_gate={'post_logits':assert_close(recovered[g:],reference[g:],TOL),'cache':[assert_close(t,expected.cache[i][k],TOL) for i,v in fs.cache.items() for k,t in enumerate(v)]}
 targets=ids[0,n+1:n+g+w+1]
 ce=lambda x:torch.nn.functional.cross_entropy(x,targets,reduction='none')
 base=ce(reference);quality={}
 for name,s in [('natural',natural),('recompute',recovered)]:
  d=ce(s)-base;quality[name]={'gap_delta_nll':float(d[:g].mean()),'w8_delta_nll':float(d[g:g+8].mean()),'w32_delta_nll':float(d[g:].mean())}
 measurements=[]
 for r in range(5):
  # Rotate policy order to avoid always measuring one policy cold or last.
  policies=['full','natural','recompute'];policies=policies[r%3:]+policies[:r%3]
  for policy in policies:
   guard.check();torch.cuda.reset_peak_memory_stats()
   _,elapsed,parts=request(policy)
   measurements.append({'repeat':r,'policy':policy,'time':elapsed,'parts':parts,'peak_allocated':torch.cuda.max_memory_allocated()})
 write(out/'measurements.json',{'model':a.model,'batch':batch,'n':n,'g':g,'w':w,'quality_first_document':quality,
   'checks':{'full':full_gate,'natural':natural_gate,'recovery':recovery_gate,'full_graph':fgate,'narrow_graph':ngate},
   'prefill':prefills,'timing':measurements,'packing_full':packing_full,'packing_narrow':packing_narrow,
   'capture_seconds':{'full':fc,'narrow':nc},'resident_tier_bytes':full_bytes+narrow_bytes,
   'full_state_bytes':state_bytes(fs),'active_state_bytes':state_bytes(ns),'checkpoint_bytes':state_bytes(initial),
   'token_log_bytes':ids[:,n:n+g].numel()*ids.element_size(),
   'scope':'Hot fixed shapes, both graphs resident. Prefix prefill separately measured; diagnostic/reference caches remain resident in peak, so peak is upper bound. Inputs already on GPU; token-log clone charged. Quality on one old document, not a quality benchmark.'})
 write(out/'summary.json',{'status':'PASS','model':a.model});seal(out)

if __name__=='__main__':main()
