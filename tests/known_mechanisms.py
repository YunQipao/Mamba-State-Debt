import argparse,json,time
from pathlib import Path
import torch
from mamba_ssm.modules.mamba2 import Mamba2
from known_state_mechanisms import apply_policy,FixedReplay
from runtime import write_json,provenance,assert_close
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); args=p.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True); torch.set_grad_enabled(False); torch.manual_seed(12)
write_json(out/'provenance.json',provenance(vars(args))); rows=[]
old=torch.ones(1,4,2,3,device='cuda'); alpha=old*.5; innovation=old*2; active=torch.tensor([True,False,True,False],device='cuda')
for mode,value in [('freeze',1),('zero',0),('decay_only',.5),('shadow',2.5)]:
    got=apply_policy(old,alpha,innovation,active,mode); assert torch.equal(got[:,active],old[:,active]*2.5); assert torch.equal(got[:,~active],old[:,~active]*value); rows.append({'mode':mode,'status':'pass','scope':'analytic single update, no research schedule'})
m=Mamba2(d_model=256,d_state=64,headdim=32,ngroups=1,layer_idx=0,device='cuda',dtype=torch.float32).eval(); c,s=m.allocate_inference_cache(2,16); replay=FixedReplay.checkpoint(c,s); x=torch.randn(2,4,256,device='cuda'); t=time.perf_counter()
for token in x.split(1,1): replay.append(token); m.step(token,c,s)
rc,rs=replay.restore(m); torch.cuda.synchronize(); e=assert_close(rs,s,{'atol':0.0002,'rtol':0.0002,'relative_l2':0.00002}); assert torch.equal(c,rc)
rows.append({'mode':'fixed_replay','status':'pass','state_error':e,'checkpoint_and_input_buffer_bytes':replay.payload_bytes,'wall_seconds_update_buffer_and_restore':time.perf_counter()-t,'scope':'same local input; full native step, including output compute; not official output-only ReplaySSM'})
write_json(out/'summary.json',{'status':'PASS','rows':rows,'full_recompute':'model_gate.py checks full model historical recomputation separately'})
