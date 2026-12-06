"""Explicit GHOST diagonal-energy mechanism adaptation, not official sequential reproduction.

Full-trajectory calibration, group1, sample all states for first128 tokens of each
calibration document. Author formula sqrt(E_state)*sqrt(E_C). Report state-axis
pruning separately from a Head aggregation, never as equal compression granularity.
"""
import argparse,gc,time
from common import *
from mamba_ssm.utils.generation import InferenceParams
from causal_conv1d import causal_conv1d_fn
from mamba2_permutation_utils import get_mamba2_layout

def state_prune(model,coordinates):
 result=copy.deepcopy(model)
 with torch.no_grad():
  for i,l in enumerate(result.backbone.layers):
   m=l.mixer;full=m.d_ssm;old=m.d_state;ids=torch.tensor(sorted(coordinates[i]),device='cuda');n=len(ids);base=m.in_proj.weight;rows=torch.cat((torch.arange(2*full,device='cuda'),2*full+ids,2*full+old+ids,torch.arange(2*full+2*old,base.shape[0],device='cuda')))
   layer=nn.Linear(base.shape[1],len(rows),bias=m.in_proj.bias is not None,device='cuda',dtype=base.dtype);layer.weight.copy_(base[rows])
   if layer.bias is not None:layer.bias.copy_(m.in_proj.bias[rows])
   m.in_proj=layer;cids=torch.cat((torch.arange(full,device='cuda'),full+ids,full+old+ids));conv=nn.Conv1d(len(cids),len(cids),m.d_conv,groups=len(cids),padding=m.d_conv-1,device='cuda',dtype=base.dtype);conv.weight.copy_(m.conv1d.weight[cids]);conv.bias.copy_(m.conv1d.bias[cids]);m.conv1d=conv;m.d_state=n
 return result.eval().requires_grad_(False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/wiki-calibration.jsonl';cfg,out=init(a.output,[data]);model=load_model(cfg['model']).requires_grad_(False);guard=Guard();ein=[torch.zeros(24,128,device='cuda',dtype=torch.float64) for _ in range(24)];eout=[torch.zeros(128,device='cuda',dtype=torch.float64) for _ in range(24)];checks=[];started=time.monotonic()
 for r in rows(data):
  guard.check();inputs={};hooks=[l.mixer.register_forward_pre_hook(lambda m,args,i=i:inputs.update({i:args[0].detach()})) for i,l in enumerate(model.backbone.layers)];ids=torch.tensor(r['tokens'][:128],device='cuda')[None];cache=InferenceParams(1024,1);model(ids,inference_params=cache)
  for h in hooks:h.remove()
  for i,l in enumerate(model.backbone.layers):
   guard.check();m=l.mixer;x=inputs[i];z,raw,dt=m.in_proj(x).split((m.d_ssm,m.d_ssm+256,24),-1);cv=causal_conv1d_fn(raw.transpose(1,2).contiguous(),m.conv1d.weight[:,0],m.conv1d.bias,activation=m.activation).transpose(1,2);xx,b,c=cv.split((1536,128,128),-1);xx=xx.reshape(1,128,24,64);delta=nn.functional.softplus(dt+m.dt_bias);decay=torch.exp(delta*(-m.A_log.float().exp()));state=torch.zeros_like(cache.key_value_memory_dict[i][1])
   for t in range(128):
    state=state*decay[:,t,:,None,None]+(delta[:,t,:,None,None]*xx[:,t,:,:,None])*b[:,t,None,None,:];ein[i]+=state.double().square().sum((0,2))
   eout[i]+=c.double().square().sum((0,1));checks.append({'id':r['id'],'layer':i,'final_state':assert_close(state,cache.key_value_memory_dict[i][1],TOL)})
  print('energy document',r['id'],flush=True)
 scores=[torch.sqrt(e+1e-10)*torch.sqrt(c[None]+1e-10) for e,c in zip(ein,eout)];head_orders=[torch.argsort(s.sum(-1),descending=True,stable=True).cpu().tolist() for s in scores];state_orders=[torch.argsort(torch.sqrt(e.sum(0)+1e-10)*torch.sqrt(c+1e-10),descending=True,stable=True).cpu().tolist() for e,c in zip(ein,eout)]
 mapping={'ghost_head':{'orders':head_orders,'counts':[20]*24,'selection':{i:sorted(o[:20]) for i,o in enumerate(head_orders)}},'ghost_state106':{'orders':state_orders,'state_coordinates':{i:sorted(o[:106]) for i,o in enumerate(state_orders)}}}
 write(out/'mappings.json',mapping);write(out/'checks.json',checks);write(out/'scores.json',{'state_energy':[v.cpu().tolist() for v in ein],'readout_energy':[v.cpu().tolist() for v in eout],'head_scores':[v.sum(-1).cpu().tolist() for v in scores]});write(out/'summary.json',{'status':'PASS','seconds':time.monotonic()-started,'official_commit':'7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e','formula':'sqrt(sum_state_squared)*sqrt(sum_C_squared)','scope':'Mechanism adaptation: 8x128 Full calibration, no sequential recalibration, no finite-horizon variants. State106 and aggregated Head20 are distinct axes.'});seal(out)
if __name__=='__main__':main()
