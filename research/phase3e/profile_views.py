"""Profiler diagnostic only, excluded from principal timings and deployment peaks."""
import argparse,time,gc
from common import *
from shared_layout import *
from phase3a_dynamic import make_plan
from phase3b0r_packed import PackedSession,attach,pack_model

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/wiki-calibration.jsonl';cfg,out=init(a.output,[data,'results/phase3e/shared-gate-v1/seal.json']);model=load_model(cfg['model']).requires_grad_(False);reorder(model,orders(cfg['model']));attach(model);docs=rows(data);ids=torch.tensor([docs[i%8]['tokens'][:129] for i in range(16)],device='cuda');records=[]
 for engine,k in [('packed',24),('shared',24),('shared',20)]:
  if engine=='shared':bind(model,[k]*24)
  else:pack_model(model,{})
  session=PackedSession(1024,make_plan(model));model(ids[:,:128],inference_params=session.params,num_last_tokens=1);session.params.seqlen_offset=128
  for _ in range(3):model(ids[:,128:],inference_params=session.params,num_last_tokens=1)
  torch.cuda.synchronize()
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
   for _ in range(5):model(ids[:,128:],inference_params=session.params,num_last_tokens=1)
   torch.cuda.synchronize()
  aggregate=[{'operator':r.key,'count':r.count,'cpu_us':r.cpu_time_total,'self_cpu_us':r.self_cpu_time_total,'device_us':r.device_time_total,'self_device_us':r.self_device_time_total,'input_shapes':r.input_shapes,'self_cpu_memory_bytes':r.self_cpu_memory_usage,'self_device_memory_bytes':r.self_device_memory_usage} for r in prof.key_averages(group_by_input_shape=True)]
  events=[{'name':r.name,'device_type':str(r.device_type),'device_us':r.device_time_total,'cpu_us':r.cpu_time_total} for r in prof.events() if 'CUDA' in str(r.device_type)]
  write(out/f'{engine}-{k}-operators.json',aggregate);write(out/f'{engine}-{k}-kernels.json',events);records.append({'engine':engine,'heads':k,'steps':5,'cuda_kernel_events':len(events),'cuda_kernel_us':sum(r['device_us'] for r in events),'operators':len(aggregate),'storage':storage_report(model) if engine=='shared' else {'all_unique_storage_bytes':unique_bytes(list(model.parameters())+list(model.buffers()))}})
 write(out/'summary.json',{'status':'PASS','configs':records,'scope':'5 decoded tokens, batch16, FP32. Profiler instrumentation ONLY. Shape/launch/copy diagnostic, never principal latency or peak.'});seal(out)
if __name__=='__main__':main()
