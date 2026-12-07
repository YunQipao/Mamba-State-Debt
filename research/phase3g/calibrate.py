"""GHOST sequential FP32 author-component port; BASS Eq3 rather than F proxy."""
import argparse,ast,types,__future__,random,gc
from common import *
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.utils.generation import InferenceParams

def author_components():
 root=ROOT/'assets/phase3g/sources/GHOST';path=root/'src/compressor/ghost.py';tree=ast.parse(path.read_text());stat=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='DiagonalStats');base=ast.parse((root/'src/compressor/base.py').read_text());method=next(x for c in base.body if isinstance(c,ast.ClassDef) and c.name=='BaseCompressor' for x in c.body if isinstance(x,ast.FunctionDef) and x.name=='apply_soft_state_pruning');scope={'torch':torch};exec(compile(ast.Module(body=[stat],type_ignores=[]),str(path),'exec',flags=__future__.annotations.compiler_flag),scope);exec(compile(ast.Module(body=[method],type_ignores=[]),str(root/'src/compressor/base.py'),'exec',flags=__future__.annotations.compiler_flag),scope);return scope['DiagonalStats'],scope['apply_soft_state_pruning']

def coefficients(m,hidden):
 assert m.ngroups==1 and m.d_state==128 and m.d_ssm==m.d_inner
 w=m.d_ssm;z,raw,dt=m.in_proj(hidden).split((w,w+256,m.nheads),-1);conv=causal_conv1d_fn(raw.transpose(1,2).contiguous(),m.conv1d.weight[:,0],m.conv1d.bias,activation=m.activation).transpose(1,2);x,b,c=conv.split((w,128,128),-1);delta=nn.functional.softplus(dt+m.dt_bias);return x.reshape(*x.shape[:-1],m.nheads,m.headdim),b,c,delta

def collect(m,h,Stats,check=True):
 x,b,c,dt=coefficients(m,h);s=h.new_zeros(h.shape[0],m.nheads,m.headdim,128);st=Stats(1,128,h.device);st.update_out(c.unsqueeze(2));energy=torch.zeros(128,device=h.device,dtype=torch.float64)
 for t in range(h.shape[1]):
  s=s*torch.exp(dt[:,t]*(-m.A_log.float().exp()))[:,:,None,None]+(dt[:,t,:,None,None]*x[:,t,:,:,None])*b[:,t,None,None,:];st.update_in(s[:,None,None]);
  if t>=min(256,h.shape[1]//4):energy+=s.double().square().sum((0,1,2))
 return st,energy,(b.double().reshape(-1,128).T@b.double().reshape(-1,128)),(c.double().reshape(-1,128).T@c.double().reshape(-1,128)),((b.double()*dt.double().square().mean(-1).sqrt().unsqueeze(-1)).reshape(-1,128).T@(b.double()*dt.double().square().mean(-1).sqrt().unsqueeze(-1)).reshape(-1,128)),s

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/language-calibration.jsonl';src='assets/phase3g/sources/GHOST';extras=[data,src+'/download-manifest.json',src+'/src/compressor/ghost.py',src+'/src/compressor/base.py'];cfg,out=init(a.output,extras);model=load_model(cfg['model']).requires_grad_(False);Stats,prune=author_components();docs=rows(data);checks=[];wc=[];wo=[];wc_dt=[];energies=[];guard=Guard()
 # One Full calibration pass; retain actual mixer inputs for independent recurrence.
 captured={};hooks=[l.mixer.register_forward_pre_hook(lambda m,a,i=i:captured.setdefault(i,[]).append(a[0].detach().clone())) for i,l in enumerate(model.backbone.layers)]
 for r in docs:model(torch.tensor(r['tokens'][:1024],device='cuda')[None])
 for h in hooks:h.remove()
 for i,l in enumerate(model.backbone.layers):
  cc=torch.zeros(128,128,device='cuda',dtype=torch.float64);oo=cc.clone();dd=cc.clone();ee=torch.zeros(128,device='cuda',dtype=torch.float64)
  for h in captured[i]:
   guard.check();st,en,b,c,bd,s=collect(l.mixer,h,Stats);cc+=b;oo+=c;dd+=bd;ee+=en;cache=InferenceParams(2048,1);l.mixer(h,inference_params=cache);checks.append({'layer':i,'native_state':assert_close(s,cache.key_value_memory_dict[i][1],TOL)})
  wc.append(cc/4096);wo.append(oo/4096);wc_dt.append(dd/4096);energies.append(ee.cpu());print('Full statistics',i,flush=True)
 def basis(a,b):
  def root(v):e,u=torch.linalg.eigh(v);return (u*e.clamp_min(0).sqrt())@u.T
  lc,lo=root(a),root(b);u,s,vh=torch.linalg.svd(lo.T@lc);q,_=torch.linalg.qr(lc@vh.T);return q.float().cpu(),s.cpu()
 qs,sv=zip(*(basis(a,b) for a,b in zip(wc,wo)));qdt,sdt=zip(*(basis(a,b) for a,b in zip(wc_dt,wo)));torch.save({'q':qs,'singular_values':sv,'q_dt':qdt,'singular_values_dt':sdt,'state_energy':energies,'gramian_write':wc,'gramian_read':wo},out/'bases.pt');write(out/'checks.json',checks)
 del captured;gc.collect();torch.cuda.empty_cache();maps={};rng=random.Random(cfg['seed']);windows=[(rng.randrange(4),rng.randrange(1024-128+1)) for _ in range(128)];write(out/'ghost-windows.json',windows)
 for rank in (112,96,64,32):
  current=copy.deepcopy(model);coords=[];scores=[]
  for i,l in enumerate(current.backbone.layers):
   guard.check();energy_in=torch.zeros(1,128,device='cuda');energy_out=energy_in.clone();m=l.mixer
   for k in range(0,128,8):
    ids=torch.tensor([docs[d]['tokens'][o:o+128] for d,o in windows[k:k+8]],device='cuda');box={};handle=m.register_forward_pre_hook(lambda mod,args:box.update({'hidden':args[0].detach()}));current(ids);handle.remove();st,*parts=collect(m,box['hidden'],Stats);energy_in+=st.E_in;energy_out+=st.E_out
    if k==0:
     nc=InferenceParams(256,8);m(box['hidden'],inference_params=nc);checks.append({'rank':rank,'layer':i,'sequential_native_state':assert_close(parts[-1],nc.key_value_memory_dict[i][1],TOL)});write(out/'checks.json',checks)
   score=(energy_in+1e-10).sqrt()*(energy_out+1e-10).sqrt();threshold=score.flatten().sort().values[128-rank];mask=score>=threshold;keep=mask[0].nonzero().flatten().tolist();assert len(keep)==rank,'Author tie retained a different rank; do not silently force top-k';coords.append(keep);scores.append(score[0].cpu().tolist());w=m.d_ssm;view=lambda start:types.SimpleNamespace(weight=m.in_proj.weight[start:start+128],bias=None if m.in_proj.bias is None else m.in_proj.bias[start:start+128]);shim=types.SimpleNamespace(results_logger=types.SimpleNamespace(save_mask=lambda mask:None));prune(shim,m,view(2*w),view(2*w+128),mask,w,1,128);print('Sequential GHOST',rank,i,flush=True)
  maps[str(rank)]={'coordinates':coords,'scores':scores};write(out/'ghost-mappings.json',maps);del current;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','official_commit':'7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e','author_components_executed':['DiagonalStats','BaseCompressor.apply_soft_state_pruning'],'ghost_processed_tokens':16384,'ghost_source_tokens':4096,'ghost_sequential_recalibration':True,'scope':'Complete sequential selection/soft surgery algorithm port to accepted state-spaces two-stream FP32; official autocast/HF adapter and original WikiText2 dataset recipe differ. BASS post-Conv B/C Eq3 primary raw, dt-weighted sensitivity saved, not F state-covariance proxy. No original environment replication claim.'});seal(out)
if __name__=='__main__':main()
