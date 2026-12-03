"""Warm-cache component benchmark; never claim model/vLLM speedups."""
import argparse,json,time,subprocess
from pathlib import Path
import numpy as np
import torch
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from replay_output_port import selective_state_update_replayssm_output_only
from runtime import write_json,provenance,assert_close
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);torch.set_grad_enabled(False);torch.manual_seed(17);write_json(out/'provenance.json',provenance(vars(a)));rows=[]
for h in [24,32]:
 b,pdim,n,L,T=1,64,128,8,16
 s0=torch.randn(b,h,pdim,n,device='cuda');A=(-torch.rand(h,device='cuda')-1)[:,None,None].expand(h,pdim,n);bias=(torch.rand(h,device='cuda')-4)[:,None].expand(h,pdim);D=torch.randn(h,pdim,device='cuda')
 inputs=[(torch.randn(b,h,pdim,device='cuda'),torch.randn(b,h,device='cuda')[:,:,None].expand(b,h,pdim),torch.randn(b,1,n,device='cuda'),torch.randn(b,1,n,device='cuda')) for _ in range(T)]
 def run(method):
  q=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
  if sum(s.strip().isdigit() for s in q.stdout.splitlines())!=1:raise RuntimeError('GPU not exclusive; component timing aborted')
  wall=time.perf_counter();init0=torch.cuda.Event(enable_timing=True);init1=torch.cuda.Event(enable_timing=True);init0.record();state=s0.clone();output=torch.empty(b,h,pdim,device='cuda');buffer=[]
  if method=='replay':
   xc=torch.zeros(b,h,L,pdim,device='cuda');dc=torch.zeros(b,h,L,device='cuda');bc=torch.zeros(b,1,L,n,device='cuda');pre=torch.empty(b,1,L,device='cuda');pos=torch.zeros(b,device='cuda',dtype=torch.int32);buffer=[xc,dc,bc,pre,pos]
  init1.record();events=[]
  for t,(x,dt,B,C) in enumerate(inputs):
   e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
   if method=='native':output=selective_state_update(state,x,dt,A,B,C,D,dt_bias=bias,dt_softplus=True)
   else:
    flush=pos==L-1
    selective_state_update_replayssm_output_only(state,x,dt,A,B,C,D,dt_bias=bias,dt_softplus=True,x_cache=xc,dt_cache=dc,B_cache=bc,bc_pre=pre,write_pos=pos,is_flush=flush,max_cache_len=L,out=output)
    pos.copy_(torch.where(flush,0,pos+1))
   e1.record();events.append((e0,e1))
  torch.cuda.synchronize();return {'wall_ms_including_init_events_dispatch':(time.perf_counter()-wall)*1000,'init_cuda_ms':init0.elapsed_time(init1),'step_cuda_ms':[x.elapsed_time(y) for x,y in events],'checkpoint_bytes':state.numel()*state.element_size(),'input_buffer_bytes':sum(v.numel()*v.element_size() for v in buffer)},state.clone(),output.clone()
 nr,ns,ny=run('native');rr,rs,ry=run('replay');tol={'atol':.001,'rtol':.0001,'relative_l2':.00002};state_error=assert_close(rs,ns,tol);output_error=assert_close(ry,ny,tol)
 for method in ['native','replay']:
  for _ in range(2):run(method)
  samples=[run(method)[0] for _ in range(30)];steps=np.array([r['step_cuda_ms'] for r in samples]);fl=[i for i in range(T) if (i+1)%L==0];nf=[i for i in range(T) if (i+1)%L!=0]
  rows.append({'heads':h,'method':method,'batch':1,'state_dim':n,'headdim':pdim,'replay_window':L,'repetitions':30,'mean_step_cuda_ms':float(steps.mean()),'std_step_cuda_ms':float(steps.mean(1).std(ddof=1)),'flush_step_cuda_ms':float(steps[:,fl].mean()) if method=='replay' else None,'nonflush_step_cuda_ms':float(steps[:,nf].mean()) if method=='replay' else None,'checkpoint_bytes':samples[0]['checkpoint_bytes'],'input_buffer_bytes':samples[0]['input_buffer_bytes'],'state_error':state_error,'output_error':output_error,'raw_samples':samples});print(h,method,rows[-1]['mean_step_cuda_ms'],flush=True)
write_json(out/'summary.json',{'status':'PASS','rows':rows,'scope':'A100 batch1 warm-cache SSM component. Includes GPU ring metadata operations; no projections/conv/model weights. CUDA event timing includes stream dispatch gaps; instrumented wall time additionally includes initialization/event bookkeeping. Not end-to-end or original serving-paper throughput.'})
