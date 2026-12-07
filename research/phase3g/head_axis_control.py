"""Post-confirmation discovery control: compress Head state, preserve Full instantaneous path."""
import argparse
from common import *
from state_runtime import *
from selection import head_selection
from dynamic import losses,measured
from gate import compare
from torch.nn import functional as F
from mamba_ssm.utils.generation import InferenceParams
from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn

class HeadStateOnly(StateTier):
 def __init__(self,m,heads,compact=True):
  super().__init__(m);assert self.groups==1;self.register_buffer('selected',torch.tensor(heads,device='cuda'));self.register_buffer('full_D',self.D);self.compact=compact;self.full_width=m.d_ssm;self.full_heads=m.nheads
  if compact:
   self.nheads=len(heads);self.head_ids=self.selected;self.A=self.A[self.selected];self.dt_bias=self.dt_bias[self.selected]
  self.D=torch.zeros(self.nheads,device='cuda');self.full_x=None
 def _project(self,h):
  z,raw,dt=F.linear(h,self.in_weight,self.in_bias).split((self.full_width,self.full_width+2*self.bc,self.full_heads),-1);return z,raw,dt[...,self.selected] if self.compact else dt
 def _split_conv(self,values):
  x,b,c=values.split((self.full_width,self.bc,self.bc),-1);self.full_x=x.reshape(*x.shape[:-1],self.full_heads,self.headdim);return self.full_x[...,self.selected,:] if self.compact else self.full_x,b.reshape(*b.shape[:-1],1,128),c.reshape(*c.shape[:-1],1,128)
 def _readout(self,y,z):
  term=y.reshape(*y.shape[:-1],self.nheads,self.headdim);term=term if self.compact else term[...,self.selected,:];x=self.full_x;self.full_x=None;expanded=torch.zeros_like(x);expanded.index_copy_(-2,self.selected,term);out=(x*self.full_D[:,None]+expanded).flatten(-2)
  if self.norm_weight is not None:out=rmsnorm_fn(out,self.norm_weight,None,z=z,eps=self.eps,group_size=self.full_width,norm_before_gate=self.norm_before_gate)
  else:out=out*F.silu(z)
  return F.linear(out,self.out_weight,self.out_bias)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/language-discovery.jsonl';cfg,out=init(a.output,[data,'research/phase3g/HEAD_AXIS_CONTROL_PROTOCOL.md','results/phase3g/confirmation-dynamic-v1/seal.json','results/phase3g/dynamic-weighted-pilot-v1/seal.json','results/phase3g/dynamic-weighted-pilot-v1/provenance.json','results/phase3e/mappings-v2/mappings.json']);master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);heads=head_selection('joint',18);compact=[HeadStateOnly(l.mixer,heads[i],True) for i,l in enumerate(model.backbone.layers)];masked=[HeadStateOnly(l.mixer,heads[i],False) for i,l in enumerate(model.backbone.layers)];identity=[HeadStateOnly(l.mixer,list(range(24)),True) for l in model.backbone.layers];source=rows(data)[:4];gates=[];records=[];guard=Guard();first=torch.tensor(source[0]['tokens'][:160],device='cuda')[None];session=StateSession(identity);iy=session.feed(model,first);native=InferenceParams(4096,1);ny=master(first,inference_params=native).logits;checks=[compare(iy,ny,TOL)]+[compare(t,native.key_value_memory_dict[i][j],TOL) for i,pair in session.cache.items() for j,t in enumerate(pair)];gates.append({'kind':'identity_vs_native','pass':all(x['pass'] for x in checks),'checks':checks});write(out/'gates.json',gates)
 if not gates[-1]['pass']:
  write(out/'summary.json',{'status':'NUMERICAL_REJECTED','documents':0,'rows':0,'scope':'Identity vsNative failed original tolerance; stop controlled effects, no threshold change.'});seal(out);return
 for r in source:
  guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];prefix=StateSession(full);prefix.feed(model,ids[:,:128]);fend=prefix.branch();fend.feed(model,ids[:,128:256]);fpost=fend.branch();fy=fpost.feed(model,ids[:,256:384]);actual=transform(prefix,compact);actual.trace={};ay=actual.feed(model,ids[:,128:256]);trace=actual.trace;actual.trace=None;reference=transform(prefix,masked);ry=reference.feed(model,ids[:,128:256]);checks=[compare(ay,ry,TOL)]
  for i,pair in actual.cache.items():checks += [compare(pair[0],reference.cache[i][0],TOL),compare(pair[1],reference.cache[i][1][:,compact[i].selected],TOL)]
  passed=all(c['pass'] for c in checks);gates.append({'id':r['id'],'kind':'compact_vs_full_state_masked_readout','pass':passed,'checks':checks});write(out/'gates.json',gates)
  if not passed:continue
  local=local_replay(model,prefix,trace,full);lift=transform(actual,full);cc=[]
  for i,pair in actual.cache.items():cc += [compare(pair[0],local.cache[i][0],TOL),compare(pair[1],local.cache[i][1][:,compact[i].selected],TOL)]
  gates.append({'id':r['id'],'kind':'same_actual_local_input','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  labels=ids[0,257:385]
  for name,state in [('zero_natural',lift),('local_exact',local),('full_gap_recompute',fend)]:
   branch=state.branch();y=branch.feed(model,ids[:,256:384]);records.append({'id':r['id'],'case':'head-stateonly-joint18','strategy':name,'windows':losses(y,labels,fy),'active_cache_bytes':cache_bytes(actual),'weights_scope':'Full in/out projections, Full D, Full RMSNorm, Full Conv and all parameter storage retained. Only18 Head SSM states stored/updated.','scope':'Post-main-confirmation discovery only, four original discovery documents, no new confirmation or algorithm claim.'});write(out/'rows.json',records)
  print(r['id'],len(records),flush=True)
 write(out/'summary.json',{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','documents':4,'rows':len(records),'scope':'State-axis confound diagnostic. Compact18-state vs Full-state masked-readout reference, identity Native, and fixed local input gates precede effects. No performance/causal generalization claim.'});seal(out)
if __name__=='__main__':main()
