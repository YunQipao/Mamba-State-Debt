"""Fresh-process static resource benchmark, identical graph optimization to Full."""
import argparse,gc,time
from common import *
from shared_layout import *
from hot_layout import hot_bind
from phase3a_dynamic import make_plan
sys.path.insert(0,str(ROOT/'research/phase3c'))
from efficiency import graph_gate,call,reset,copied
from performance import NativeSession
from phase3b0_run import measure

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--engine',choices=['native','packed','shared','physical','hot'],required=True);p.add_argument('--heads',type=int,default=24);p.add_argument('--batch',type=int,default=16);a=p.parse_args();data='results/phase3f/data-v1/language-calibration.jsonl';cfg,out=init(a.output,[data,'results/phase3e/shared-gate-v1/seal.json','research/phase3c/efficiency.py','research/phase3d/performance.py'],spec={**vars(a),'precision':'float32','prefix':128,'decode':128,'repeats':9})
 assert json.loads((ROOT/'results/phase3e/shared-gate-v1/summary.json').read_text())['status']=='PASS'
 model=load_model(cfg['model']).requires_grad_(False);order=orders(cfg['model']);selection={i:sorted(o[:a.heads]) for i,o in enumerate(order)}
 reference=physical_selection(model,selection) if a.engine in ('shared','hot','packed') else None
 if a.engine=='physical':
  old=model;model=physical_selection(old,selection);del old
 if a.engine in ('shared','hot'):reorder(model,order)
 if a.engine in ('shared','packed','hot'):
  attach(model)
  if a.engine=='shared':bind(model,[a.heads]*24)
  elif a.engine=='hot':hot_bind(model,[a.heads]*24)
  else:pack_model(model,selection)
  session=PackedSession(2048,make_plan(model));session.params.max_batch_size=a.batch
 else:
  assert a.engine=='physical' or a.heads==24;session=NativeSession(a.batch)
 docs=rows(data);ids=torch.tensor([docs[i%8]['tokens'][:256] for i in range(a.batch)],device='cuda');native_checks=[]
 if reference is not None:
  ref_session=NativeSession(a.batch);t0=time.monotonic();ya=model(ids[:,:128],inference_params=session.params,num_last_tokens=0).logits;yb=reference(ids[:,:128],inference_params=ref_session.params,num_last_tokens=0).logits;torch.cuda.synchronize();gate_prefill_seconds=time.monotonic()-t0;native_checks.append(assert_close(ya,yb,TOL));session.params.seqlen_offset=ref_session.params.seqlen_offset=128
  for k in range(128,160):native_checks.append(assert_close(call(model,session,ids[:,k:k+1]),call(reference,ref_session,ids[:,k:k+1]),TOL))
  for i,pair in session.cache.items():
   selected=selection[i];perm=torch.arange(a.heads,device='cuda') if a.engine=='packed' else torch.tensor([selected.index(h) for h in order[i][:a.heads]],device='cuda');channels=(perm[:,None]*64+torch.arange(64,device='cuda')).flatten();cv=torch.cat((channels,torch.arange(a.heads*64,a.heads*64+256,device='cuda')))
   native_checks.append(assert_close(pair[0],ref_session.cache[i][0].index_select(1,cv),TOL));native_checks.append(assert_close(pair[1],ref_session.cache[i][1].index_select(1,perm),TOL))
  write(out/'native_gate.json',{'status':'PASS','batch':a.batch,'heads':a.heads,'checks':native_checks,'diagnostic_full_vocab_prefill_both_paths_seconds':gate_prefill_seconds});session.cache.clear();session.params.seqlen_offset=0;del reference,ref_session,ya,yb
 gc.collect();torch.cuda.empty_cache();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();cold=time.monotonic();call(model,session,ids[:,:128]);torch.cuda.synchronize();cold=time.monotonic()-cold;session.params.seqlen_offset=128
 graph,static,output,capture_seconds,checks=graph_gate(model,session,ids[:,128:],32);guard=Guard();records=[]
 def prefill():
  if a.engine in ('shared','packed','hot'):
   # Keep captured state addresses. PackedHost allocates at offset0, so use a
   # temporary prefill session then copy into graph-owned buffers; charge it.
   temp=PackedSession(2048,session.plan);temp.params.max_batch_size=a.batch;call(model,temp,ids[:,:128]);reset(session,temp.cache);temp.params.width_session=None;temp.cache.clear()
  else:
   session.params.seqlen_offset=0;call(model,session,ids[:,:128])
  session.params.seqlen_offset=128
 def request(graph_mode,check=False):
  prefill();ys=[]
  for k in range(128,256):
   if graph_mode:static.copy_(ids[:,k:k+1]);graph.replay();value=output
   else:value=call(model,session,ids[:,k:k+1])
   if check:ys.append(value.clone())
  return torch.cat(ys,1) if check else None
 # Whole request gate catches stale captured cache after a fresh prefill.
 expected=request(False,True);reference_cache=copied(session);actual=request(True,True)
 request_checks={'logits':assert_close(actual,expected,TOL),'cache':[assert_close(t,reference_cache[i][j],TOL) for i,pair in session.cache.items() for j,t in enumerate(pair)]}
 write(out/'request-gate.json',request_checks);del actual,expected,reference_cache;gc.collect();torch.cuda.empty_cache()
 for mode in ('eager','graph'):
  request(mode=='graph');torch.cuda.synchronize()
  for repeat in range(9):
   guard.check();torch.cuda.reset_peak_memory_stats();_,t=measure(lambda:request(mode=='graph'));records.append({'mode':mode,'repeat':repeat,'request_seconds':t['wall_seconds'],'cuda_stream_seconds':t['stream_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved()})
  times=[]
  for repeat in range(9):
   prefill()
   def decode():
    for k in range(32):
     if mode=='graph':static.copy_(ids[:,128+k:129+k]);graph.replay()
     else:call(model,session,ids[:,128+k:129+k])
   _,t=measure(decode);times.append(t['wall_seconds']/32)
  write(out/f'tpot-{mode}.json',times)
 ttft=[]
 for _ in range(9):
  _,t=measure(prefill);ttft.append(t['wall_seconds'])
 write(out/'warm-ttft.json',ttft)
 write(out/'rows.json',records);report=storage_report(model) if a.engine in ('shared','hot') else {'all_unique_storage_bytes':unique_bytes(list(model.parameters())+list(model.buffers())),'parameter_unique_storage_bytes':unique_bytes(list(model.parameters()))}
 write(out/'summary.json',{'status':'PASS','engine':a.engine,'heads':a.heads,'batch':a.batch,'cold_prefill_seconds':cold,'prefill_scope':'After independent Native gate (warm)' if a.engine in ('shared','hot','packed') else 'First actual request prefill in this process; disk caches inherited','capture_seconds':capture_seconds,'graph_gate':checks,'whole_request_gate':request_checks,'warm_ttft_seconds':ttft,'storage':report,'cache_bytes':sum(t.numel()*t.element_size() for p in session.cache.values() for t in p),'peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in records),'scope':'Static fixed width, FP32. Fresh process; eager timing retains Graph allocation, peak includes Graph/workspace. No dynamic speedup inferred.'});seal(out)
if __name__=='__main__':main()
