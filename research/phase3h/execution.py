"""Conditional compact-state benchmark; same Eager/Graph protocol for both Full paths."""
import argparse,gc
from hcommon import *
from selection import resident
from h_runtime import compact_build
from state_runtime import StateSession,make_tiers,attach_state
sys.path.insert(0,str(ROOT/'research/phase3c'))
from efficiency import graph_gate,call,copied
from performance import NativeSession
from phase3b0_run import measure
from runtime import assert_close

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--engine',choices=['native','state-full','auto','bass-112','sparr-112','sparfull-112'],required=True);p.add_argument('--batch',type=int,choices=[1,16,32],required=True);a=p.parse_args();data=CFG['data']+'/language-calibration.jsonl';extra=[data,'research/phase3h/CONFIRMATION_LOCK.json','research/phase3h/PERFORMANCE_PROTOCOL.md','results/phase3h/analysis-v1/seal.json','results/phase3h/confirmation-static-v1/seal.json','results/phase3h/validation-workspace-v1/seal.json','results/phase3g/spar-weighted112-v1/seal.json','results/phase3g/calibration-v1/bases.pt','research/phase3c/efficiency.py','research/phase3d/performance.py'];cfg,out=init(a.output,extra,spec={'engine':a.engine,'batch':a.batch,'prefix':128,'decode':128,'timing_steps':32,'repeats':9,'precision':'float32','condition':'H frozen simultaneous static language+three-memory usability'});analysis=json.loads((ROOT/'results/phase3h/analysis-v1/analysis.json').read_text());qualified=[n for n in ('sparfull-112','sparr-112','bass-112') if analysis['static'][n]['joint_usability_pass']];assert qualified,'No H quality-qualified deployment point'
 if a.engine=='auto':a.engine=qualified[0]
 assert a.engine in ('native','state-full') or a.engine==qualified[0],'Fixed priority violated';master=load_model(cfg['model']).requires_grad_(False);ids=torch.tensor([r['tokens'][:256] for r in rows(data) for _ in range(8)][:a.batch],device='cuda');assert ids.shape==(a.batch,256)
 if a.engine=='native':model=master;tiers=None;session=NativeSession(a.batch)
 elif a.engine=='state-full':model=attach_state(master);tiers=make_tiers(model);session=StateSession(tiers,a.batch)
 else:
  model,tiers,padded,description=compact_build(master,a.engine);session=StateSession(tiers,a.batch)
 construction_peak_allocated=torch.cuda.max_memory_allocated();torch.cuda.synchronize();t0=time.monotonic();y=call(model,session,ids[:,:128]);session.params.seqlen_offset=128;torch.cuda.synchronize();first_prefill=time.monotonic()-t0;checks=[]
 if a.engine not in ('native','state-full'):reference=StateSession(padded,a.batch)
 else:reference=NativeSession(a.batch)
 call(master if a.engine in ('native','state-full') else model,reference,ids[:,:128]);reference.params.seqlen_offset=128
 for k in range(128,160):
  got=call(model,session,ids[:,k:k+1]);checks.append(assert_close(got,call(master if a.engine in ('native','state-full') else model,reference,ids[:,k:k+1]),TOL))
 for i,pair in session.cache.items():
  for j,t in enumerate(pair):
   expected=reference.cache[i][j]
   if a.engine not in ('native','state-full') and j==1:expected=expected[...,:tiers[i].d_state]
   checks.append(assert_close(t,expected,TOL))
 whole=StateSession(tiers,a.batch) if tiers else NativeSession(a.batch);wy=call(model,whole,ids[:,:160]);checks.append(assert_close(got,wy,TOL))
 for i,pair in session.cache.items():
  for j,t in enumerate(pair):checks.append(assert_close(t,whole.cache[i][j],TOL))
 for index in sorted({0,a.batch-1}):
  one=StateSession(tiers,1) if tiers else NativeSession(1);oy=call(model,one,ids[index:index+1,:160]);checks.append(assert_close(oy,wy[index:index+1],TOL))
  for i,pair in one.cache.items():
   for j,t in enumerate(pair):checks.append(assert_close(t,whole.cache[i][j][index:index+1],TOL))
 del whole,wy,one,oy,got
 write(out/'batch-gate.json',{'status':'PASS','checks':checks,'scope':'Compact vs padded accepted quality reference, or same-batch Native. Original tolerance unchanged.'});del reference,y,expected,t,pair
 if a.engine not in ('native','state-full'):del padded
 if model is not master:del master
 gc.collect();torch.cuda.empty_cache();guard=Guard()
 def prefill():
  for pair in session.cache.values():
   for t in pair:t.zero_()
  session.params.seqlen_offset=0;call(model,session,ids[:,:128]);session.params.seqlen_offset=128
 prefill();baseline=torch.cuda.memory_allocated();reserved_before=torch.cuda.memory_reserved();graph,static,output,capture_seconds,graph_checks=graph_gate(model,session,ids[:,128:],32);graph_extra_allocated=torch.cuda.memory_allocated()-baseline;graph_extra_reserved=torch.cuda.memory_reserved()-reserved_before
 def request(graph_mode,check=False,length=128):
  prefill();values=[]
  for k in range(length):
   if graph_mode:static.copy_(ids[:,128+k:129+k]);graph.replay();v=output
   else:v=call(model,session,ids[:,128+k:129+k])
   if check:values.append(v.clone())
  return torch.cat(values,1) if check else None
 expected=request(False,True);cache=copied(session);actual=request(True,True);wholechecks=[assert_close(actual,expected,TOL)]+[assert_close(t,cache[i][j],TOL) for i,pair in session.cache.items() for j,t in enumerate(pair)];write(out/'request-gate.json',{'status':'PASS','checks':wholechecks});del actual,expected,cache;gc.collect();torch.cuda.empty_cache();records=[]
 for mode in ('eager','graph'):
  request(mode=='graph');torch.cuda.synchronize()
  for repeat in range(9):
   guard.check();torch.cuda.reset_peak_memory_stats();_,t=measure(lambda:request(mode=='graph'));prefill()
   def decode():
    for k in range(32):
     if mode=='graph':static.copy_(ids[:,128+k:129+k]);graph.replay()
     else:call(model,session,ids[:,128+k:129+k])
   _,dt=measure(decode);_,ttft=measure(prefill);records.append({'mode':mode,'repeat':repeat,'request_seconds':t['wall_seconds'],'stream_seconds':t['stream_seconds'],'tpot_seconds':dt['wall_seconds']/32,'ttft_seconds':ttft['wall_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved()});write(out/'rows.json',records)
 finish(out,{'status':'PASS','engine':a.engine,'batch':a.batch,'first_prefill_in_process_seconds':first_prefill,'capture_seconds':capture_seconds,'graph_checks':graph_checks,'model_and_tier_unique_storage_bytes':resident(model,tiers),'model_parameter_unique_bytes':unique_bytes(list(model.parameters())),'basis_and_tier_buffers_unique_bytes':unique_bytes([b for t in (tiers or []) for b in t.buffers()]),'cache_bytes':sum(t.numel()*t.element_size() for p in session.cache.values() for t in p),'conv_cache_bytes':sum(p[0].numel()*p[0].element_size() for p in session.cache.values()),'ssm_cache_bytes':sum(p[1].numel()*p[1].element_size() for p in session.cache.values()),'basis_unique_storage_bytes':unique_bytes([t.q for t in (tiers or []) if t.q is not None]),'construction_peak_allocated_with_diagnostic_master_bytes':construction_peak_allocated,'checkpoint_bytes':0,'replay_buffer_bytes':0,'dormant_state_bytes':0,'input_projection_shapes':[list(l.mixer.in_proj.weight.shape) for l in model.backbone.layers],'conv_cache_shapes':[list(p[0].shape) for p in session.cache.values()],'ssm_cache_shapes':[list(p[1].shape) for p in session.cache.values()],'ranks':[t.d_state for t in tiers] if tiers else [128]*24,'graph_extra_allocated_bytes':graph_extra_allocated,'graph_extra_reserved_bytes':graph_extra_reserved,'scope':'Static only. Native Full and state-runtime Full get identical applicable Graph optimization. No dormant checkpoint/history, no dynamic recovery or past-token quality repair claimed. Eager retains measured Graph residency; tier buffers share underlying model storages and must not be added twice.'})
if __name__=='__main__':main()
