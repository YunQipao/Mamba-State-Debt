"""Actual physical axes and post-Conv balanced subspace mechanism (not official full replication)."""
import argparse,gc
from common import *
from ghost_control import state_prune
from phase3b0r_packed import PackedMixer,PackedSession,attach
from phase3a_dynamic import make_plan
from quality import gate_native
from mamba_ssm.utils.generation import InferenceParams
from causal_conv1d import causal_conv1d_fn

class Rotated(PackedMixer):
 def __init__(self,m,q):
  super().__init__(m,list(range(m.nheads)),False);self.register_buffer('q',q.float());self.d_state=q.shape[1]
 def _split_conv(self,values):
  x,b,c=values.split((self.conv_width,self.bc,self.bc),-1)
  return x.reshape(*x.shape[:-1],self.nheads,self.headdim),(b@self.q).unsqueeze(-2),(c@self.q).unsqueeze(-2)

def rotate_model(master,qs):
 result=copy.deepcopy(master);attach(result)
 for i,l in enumerate(result.backbone.layers):l.mixer.packed=Rotated(l.mixer,qs[i])
 return result

def channel_prune(master,keep):
 result=copy.deepcopy(master)
 with torch.no_grad():
  for l in result.backbone.layers:
   m=l.mixer;w=m.d_ssm;n=m.d_state;score=(m.in_proj.weight[w:2*w].square().sum(-1)*m.out_proj.weight.square().sum(0)).reshape(m.nheads,m.headdim).sum(0);ids=torch.argsort(score,descending=True,stable=True)[:keep].sort().values;features=(torch.arange(m.nheads,device='cuda')[:,None]*m.headdim+ids).flatten();r=torch.cat((features,w+features,torch.arange(2*w,m.in_proj.weight.shape[0],device='cuda')))
   ip=nn.Linear(m.d_model,len(r),bias=m.in_proj.bias is not None,device='cuda');ip.weight.copy_(m.in_proj.weight[r]);
   if ip.bias is not None:ip.bias.copy_(m.in_proj.bias[r])
   op=nn.Linear(len(features),m.d_model,bias=m.out_proj.bias is not None,device='cuda');op.weight.copy_(m.out_proj.weight[:,features]);
   if op.bias is not None:op.bias.copy_(m.out_proj.bias)
   conv_ids=torch.cat((features,torch.arange(w,m.conv1d.weight.shape[0],device='cuda')));cv=nn.Conv1d(len(conv_ids),len(conv_ids),m.d_conv,groups=len(conv_ids),padding=m.d_conv-1,device='cuda');cv.weight.copy_(m.conv1d.weight[conv_ids]);cv.bias.copy_(m.conv1d.bias[conv_ids]);m.in_proj=ip;m.out_proj=op;m.conv1d=cv;m.norm.weight=nn.Parameter(m.norm.weight[features].clone());m.norm.group_size=len(features);m.headdim=keep;m.d_ssm=len(features);m.d_inner=len(features);m.expand=len(features)/m.d_model
 return result.eval().requires_grad_(False)

def covariances(master,docs):
 cov=[torch.zeros(128,128,device='cuda',dtype=torch.float64) for _ in range(24)];obs=[c.clone() for c in cov];checks=[]
 for r in docs:
  inputs={};hooks=[l.mixer.register_forward_pre_hook(lambda m,a,i=i:inputs.update({i:a[0].detach()})) for i,l in enumerate(master.backbone.layers)];ids=torch.tensor(r['tokens'][:128],device='cuda')[None];cache=InferenceParams(1024,1);master(ids,inference_params=cache)
  for h in hooks:h.remove()
  for i,l in enumerate(master.backbone.layers):
   m=l.mixer;z,raw,dt=m.in_proj(inputs[i]).split((1536,1792,24),-1);cv=causal_conv1d_fn(raw.transpose(1,2).contiguous(),m.conv1d.weight[:,0],m.conv1d.bias,activation=m.activation).transpose(1,2);x,b,c=cv.split((1536,128,128),-1);x=x.reshape(1,128,24,64);delta=nn.functional.softplus(dt+m.dt_bias);decay=torch.exp(delta*(-m.A_log.exp()));state=torch.zeros_like(cache.key_value_memory_dict[i][1])
   for t in range(128):
    state=state*decay[:,t,:,None,None]+(delta[:,t,:,None,None]*x[:,t,:,:,None])*b[:,t,None,None,:];ss=state.reshape(-1,128).double();cov[i]+=ss.T@ss/ss.shape[0]
   cc=c.reshape(-1,128).double();obs[i]+=cc.T@cc;checks.append({'layer':i,'id':r['id'],'error':assert_close(state,cache.key_value_memory_dict[i][1],TOL)})
 qs=[]
 for a,b in zip(cov,obs):
  def root(v):
   e,u=torch.linalg.eigh(v);return (u*e.clamp_min(0).sqrt())@u.T
  lc,lo=root(a),root(b);u,s,vh=torch.linalg.svd(lo.T@lc);q,_=torch.linalg.qr(lc@vh.T);qs.append(q.float())
 return qs,checks

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1';gp='results/phase3e/ghost-calibration-v1/mappings.json';cfg,out=init(a.output,[data+'/language-calibration.jsonl',data+'/language-discovery.jsonl',data+'/memory-discovery.jsonl',gp,'results/phase3f/multi-axis-v2/provenance.json','results/phase3f/multi-axis-v2/gates.json','results/phase3f/multi-axis-v2/rows.json','results/phase3f/multi-axis-v2/balanced-bases.pt']);master=load_model().requires_grad_(False);guard=Guard();coordinates={int(k):v for k,v in json.loads((ROOT/gp).read_text())['ghost_state106']['state_coordinates'].items()};qs=torch.load(ROOT/'results/phase3f/multi-axis-v2/balanced-bases.pt',map_location='cuda',weights_only=False);records=[{**r,'source_run':'results/phase3f/multi-axis-v2'} for r in json.loads((ROOT/'results/phase3f/multi-axis-v2/rows.json').read_text())];gates=json.loads((ROOT/'results/phase3f/multi-axis-v2/gates.json').read_text());
 tests=rows(data+'/language-discovery.jsonl')+[r for r in rows(data+'/memory-discovery.jsonl') if r['delay_inserted_tokens']==128]
 # All-state coordinate transforms are an Oracle diagnostic, not trained deployment.
 for name in ('head21state32','balanced128','balanced106'):
  guard.check();rot=name.startswith('balanced')
  if name=='full':m=master
  elif name=='head20':m=candidate(master,'gradient')
  elif name=='state106':m=state_prune(master,coordinates)
  elif name=='channel52':m=channel_prune(master,52)
  elif name=='channel56':m=channel_prune(master,56)
  elif name=='channel56state30':m=state_prune(channel_prune(master,56),{i:sorted(json.loads((ROOT/gp).read_text())['ghost_state106']['orders'][i][:30]) for i in range(24)})
  elif name=='head21state32':m=state_prune(physical_selection(master,{i:sorted(orders('mamba2-130m')[i][:21]) for i in range(24)}),{i:sorted(json.loads((ROOT/gp).read_text())['ghost_state106']['orders'][i][:32]) for i in range(24)})
  elif name=='channel56state122':m=state_prune(channel_prune(master,56),{i:sorted(json.loads((ROOT/gp).read_text())['ghost_state106']['orders'][i][:122]) for i in range(24)})
  elif name=='head22state116':m=state_prune(physical_selection(master,{i:sorted(orders('mamba2-130m')[i][:22]) for i in range(24)}),{i:sorted(json.loads((ROOT/gp).read_text())['ghost_state106']['orders'][i][:116]) for i in range(24)})
  else:m=rotate_model(master,[q[:,:int(name[8:])] for q in qs])
  cal=rows(data+'/language-calibration.jsonl')[0]
  if not rot:g=gate_native(m,cal)
  else:
   ids=torch.tensor(cal['tokens'][:160],device='cuda')[None];cache=PackedSession(4096,make_plan(m));ya=m(ids[:,:128],inference_params=cache.params).logits;cache.params.seqlen_offset=128;ys=[]
   for t in ids[:,128:].split(1,1):ys.append(m(t,inference_params=cache.params).logits);cache.params.seqlen_offset+=1
   fullcache=PackedSession(4096,make_plan(m));yb=m(ids,inference_params=fullcache.params).logits;vals=[errors(torch.cat(ys,1),yb[:,128:])];ok=bool(torch.allclose(torch.cat(ys,1),yb[:,128:],atol=TOL['atol'],rtol=TOL['rtol'])) and vals[0]['relative_l2']<=TOL['relative_l2'];
   for i,pair in cache.cache.items():
    for j,t in enumerate(pair):
     e=errors(t,fullcache.cache[i][j]);ok=ok and bool(torch.allclose(t,fullcache.cache[i][j],atol=TOL['atol'],rtol=TOL['rtol'])) and e['relative_l2']<=TOL['relative_l2'];vals.append(e)
   if name=='balanced128':
    vals.append(assert_close(yb,master(ids).logits,TOL))
    native_cache=InferenceParams(4096,1);master(ids,inference_params=native_cache)
    for i,pair in fullcache.cache.items():
     vals.append(assert_close(pair[0],native_cache.key_value_memory_dict[i][0],TOL));expected_state=native_cache.key_value_memory_dict[i][1]@qs[i];vals.append(assert_close(pair[1],expected_state,TOL))
    wrong=errors(fullcache.cache[0][1].roll(1,-1),native_cache.key_value_memory_dict[0][1]@qs[0]);assert wrong['relative_l2']>TOL['relative_l2'],'Wrong coordinate negative not detected'
    del native_cache
   g={'pass':ok,'checks':vals,'cache_bytes':sum(t.numel()*t.element_size() for pair in cache.cache.values() for t in pair),'parameter_bytes':unique_bytes(list(m.parameters())),'all_resident_parameter_buffer_bytes':unique_bytes(list(m.parameters())+list(m.buffers()))}
  if g['pass']:
   # Diagnostic steady Eager microbenchmark only; not whole-request/serving benefit.
   from phase3b0_run import measure
   ids=torch.tensor(cal['tokens'][:160],device='cuda')[None];timing=[]
   for repeat in range(6):
    cs=PackedSession(4096,make_plan(m)) if rot else InferenceParams(4096,1);params=cs.params if rot else cs;m(ids[:,:128],inference_params=params);params.seqlen_offset=128
    def steps():
     for t in ids[:,128:].split(1,1):m(t,inference_params=params,num_last_tokens=1);params.seqlen_offset+=1
    _,elapsed=measure(steps)
    if repeat:timing.append(elapsed['wall_seconds']/32)
   g['eager_decode_seconds_per_token']=timing
  gates.append({'model':name,**g});write(out/'gates.json',gates)
  if g['pass']:
   for r in tests:
    guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None]
    if rot:
     cache=PackedSession(4096,make_plan(m));y=m(ids,inference_params=cache.params).logits
    else:y=m(ids).logits
    records.append({'model':name,'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'delay':r.get('delay_inserted_tokens'),**stats(y,r)})
  write(out/'rows.json',records);print(name,g['pass'],len(records),flush=True)
  if m is not master:del m
  gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTIONS' if any(not g['pass'] for g in gates) else 'PASS','deferred_resource_shapes':['channel56state122','head22state116','channel56state30'],'inherited_valid_models':['full','head20','state106','channel52','channel56'],'scope':'Resource-limited continuation of unprocessed models only. Discovery only; separate cache/weight axes. GHOST inherited limited calibration; BASS-style empirical joint Gramian uniform rank with runtime post-Conv Q, no official/SPAR-R full reproduction. Balanced model retains full base and packed copies; not deployment compression.'});seal(out)
if __name__=='__main__':main()
