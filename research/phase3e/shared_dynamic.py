"""Existing Freeze switching with shared weights; full dormant cache charged."""
import argparse,gc,time
from common import *
from shared_layout import *
from phase3a_dynamic import make_plan
from phase3b0r_packed import PackedSession,narrow_cache,widen_cache
from phase3b0_run import measure
sys.path.insert(0,str(ROOT/'research/phase3c'))
from efficiency import call

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/wiki-calibration.jsonl';cfg,out=init(a.output,[data,'results/phase3e/shared-gate-v1/seal.json']);model=load_model(cfg['model']).requires_grad_(False);reorder(model,orders(cfg['model']));attach(model);tiers={k:[SharedMixer(l.mixer,k) for l in model.backbone.layers] for k in (24,20)};bound_tiers=tiers;full=make_plan(model);docs=rows(data);guard=Guard();records=[]
 def choose(k):
  for l,t in zip(model.backbone.layers,bound_tiers[k]):l.mixer.packed=t
 def execute(batch,narrow):
  ids=torch.tensor([docs[i%8]['tokens'][:193] for i in range(batch)],device='cuda');choose(24);initial=PackedSession(2048,full);initial.params.max_batch_size=batch;call(model,initial,ids[:,:128]);initial.params.seqlen_offset=128;components={}
  if narrow:
   _,tm=measure(lambda:choose(20));components['down_bind_seconds']=tm['wall_seconds'];compact,tm=measure(lambda:narrow_cache(model,initial));compact.params.max_batch_size=batch;components['cache_gather_seconds']=tm['wall_seconds'];session=compact
  else:session=initial
  gap=[]
  for k in range(128,160):gap.append(call(model,session,ids[:,k:k+1]).clone());session.params.seqlen_offset+=1
  active=sum(t.numel()*t.element_size() for v in session.cache.values() for t in v);dormant=sum(t.numel()*t.element_size() for v in initial.cache.values() for t in v) if narrow else 0
  if narrow:
   initial,tm=measure(lambda:widen_cache(model,initial,session));components['cache_scatter_seconds']=tm['wall_seconds'];_,tm=measure(lambda:choose(24));components['up_bind_seconds']=tm['wall_seconds'];session=initial
  post=[]
  for k in range(160,192):post.append(call(model,session,ids[:,k:k+1]).clone());session.params.seqlen_offset+=1
  return {'gap_logits':torch.cat(gap,1),'post_logits':torch.cat(post,1),'cache':{i:tuple(t.clone() for t in v) for i,v in session.cache.items()},'components':components,'active_bytes':active,'retained_full_dormant_buffer_bytes':dormant,'ids':ids}
 for batch in (1,16):
  for narrow in (False,True):
   guard.check();reference_tiers={k:[PackedMixer(l.mixer,list(range(k)),False) for l in model.backbone.layers] for k in (24,20)};bound_tiers=reference_tiers;expected=execute(batch,narrow);bound_tiers=tiers;actual=execute(batch,narrow);gate={'gap':assert_close(actual['gap_logits'],expected['gap_logits'],TOL),'post':assert_close(actual['post_logits'],expected['post_logits'],TOL),'cache':[assert_close(t,expected['cache'][i][j],TOL) for i,pair in actual['cache'].items() for j,t in enumerate(pair)]};quality={'gap_nll_per_sequence':nn.functional.cross_entropy(actual['gap_logits'].flatten(0,1).float(),actual['ids'][:,129:161].flatten(),reduction='none').reshape(batch,32).mean(1).cpu().tolist(),'post_nll_per_sequence':nn.functional.cross_entropy(actual['post_logits'].flatten(0,1).float(),actual['ids'][:,161:193].flatten(),reduction='none').reshape(batch,32).mean(1).cpu().tolist(),'independent_source_documents':min(batch,8),'scope':'Already-viewed calibration inputs, engineering coupling only; not independent quality confirmation.'};component_times=actual['components'];del actual,expected,reference_tiers;gc.collect();torch.cuda.empty_cache()
   # Request timings below exclude diagnostic clones/reference snapshots by a separate lean path.
   ids=torch.tensor([docs[i%8]['tokens'][:193] for i in range(batch)],device='cuda');times=[];parts=[]
   for repeat in range(5):
    choose(24);session=PackedSession(2048,full);session.params.max_batch_size=batch;torch.cuda.synchronize();start=time.monotonic();call(model,session,ids[:,:128]);session.params.seqlen_offset=128
    if narrow:choose(20);compact=narrow_cache(model,session);compact.params.max_batch_size=batch;live=compact
    else:live=session
    for k in range(128,160):call(model,live,ids[:,k:k+1]);live.params.seqlen_offset+=1
    if narrow:widen_cache(model,session,compact);choose(24)
    for k in range(160,192):call(model,session,ids[:,k:k+1]);session.params.seqlen_offset+=1
    torch.cuda.synchronize();times.append(time.monotonic()-start)
   records.append({'batch':batch,'narrow':narrow,'times_seconds':times,'isolated_switch_component_seconds':component_times,'quality':quality,'gate':gate,'active_cache_bytes':sum(t.numel()*t.element_size() for v in live.cache.values() for t in v),'retained_full_bytes':sum(t.numel()*t.element_size() for v in session.cache.values() for t in v) if narrow else 0,'scope':'Full128→Narrow32→Full32, Freeze inactive Conv+SSM, no clean recovery checkpoint, no replay. Eager only, independent accepted Packed-path gate, reference tensors excluded from request timing.'});write(out/'rows.json',records)
 write(out/'summary.json',{'status':'PASS','configs':len(records),'unique_all_tier_parameter_and_buffer_storage_bytes':unique_bytes(list(model.parameters())+[t for tier in tiers.values() for mixer in tier for t in mixer.buffers()]),'scope':'Existing Freeze mechanism, diagnostic switching and storage cost only; no dynamic trained quality or speedup claim.'});seal(out)
if __name__=='__main__':main()
