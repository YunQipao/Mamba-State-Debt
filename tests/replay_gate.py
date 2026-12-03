"""Official ReplaySSM CUDA kernel import port vs official Mamba step.

Only same-input recurrence interface; no width schedules/hypothesis tests.
"""
import argparse,json,time,traceback,itertools
from pathlib import Path
import torch
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from replay_output_port import selective_state_update_replayssm_output_only
from runtime import provenance,write_json,errors,assert_close
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); torch.set_grad_enabled(False); torch.manual_seed(123)
write_json(out/'provenance.json',provenance(vars(a))); rows=[]; begin=time.perf_counter()
for b,h,pdim,g,n,L in [(1,24,64,1,128,8),(2,24,64,1,128,8),(1,32,64,1,128,8),(2,16,32,4,64,4)]:
    row={'batch':b,'heads':h,'headdim':pdim,'groups':g,'state_dim':n,'buffer':L}
    try:
        state=torch.randn(b,h,pdim,n,device='cuda'); ref=state.clone(); xcache=torch.zeros(b,h,L,pdim,device='cuda'); dtcache=torch.zeros(b,h,L,device='cuda'); bcache=torch.zeros(b,g,L,n,device='cuda'); bcpre=torch.empty(b,g,L,device='cuda'); pos=torch.zeros(b,device='cuda',dtype=torch.int32)
        A=(-torch.rand(h,device='cuda')-1)[:,None,None].expand(h,pdim,n); bias=(torch.rand(h,device='cuda')-4)[:,None].expand(h,pdim); D=torch.randn(h,pdim,device='cuda'); errs=[]; stateerrs=[]
        for t in range(2*L+3):
            x=torch.randn(b,h,pdim,device='cuda'); dt=torch.randn(b,h,device='cuda')[:,:,None].expand(b,h,pdim); B=torch.randn(b,g,n,device='cuda'); C=torch.randn_like(B); flush=pos==L-1
            expected=selective_state_update(ref,x,dt,A,B,C,D,dt_bias=bias,dt_softplus=True)
            actual=torch.empty_like(x)
            selective_state_update_replayssm_output_only(state,x,dt,A,B,C,D,dt_bias=bias,dt_softplus=True,x_cache=xcache,dt_cache=dtcache,B_cache=bcache,bc_pre=bcpre,write_pos=pos,is_flush=flush,max_cache_len=L,out=actual)
            errs.append(assert_close(actual,expected,{'atol':0.001,'rtol':0.0001,'relative_l2':0.00002}))
            if flush.all(): stateerrs.append(assert_close(state,ref,{'atol':0.001,'rtol':0.0001,'relative_l2':0.00002}))
            pos.copy_(torch.where(flush,0,pos+1))
        row.update(status='pass',output_errors=errs,flush_state_errors=stateerrs,cache_bytes=state.numel()*state.element_size(),replay_buffer_bytes=sum(t.numel()*t.element_size() for t in [xcache,dtcache,bcache,bcpre,pos]),checkpoint_written_every=L)
    except Exception as e: row.update(status='fail',error=str(e),traceback=traceback.format_exc())
    rows.append(row); print(row['heads'],row['status'],row.get('error',''),flush=True)
write_json(out/'cases.json',rows); write_json(out/'summary.json',{'status':'PASS' if all(r['status']=='pass' for r in rows) else 'FAIL','cases':len(rows),'passed':sum(r['status']=='pass' for r in rows),'wall_seconds':time.perf_counter()-begin,'scope':'official kernels with standalone import/API port; neither vLLM serving reproduction nor width recovery algorithm'})
