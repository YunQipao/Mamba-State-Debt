"""Released primary GHOST2 per-sample product, sequential soft-mode FP32 port."""
import argparse,ast,__future__,types,gc
from common import *
from calibrate import coefficients,author_components
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/language-calibration.jsonl';source='assets/phase3g/sources/GHOST/src/compressor/ghost2.py';cfg,out=init(a.output,[data,source,'assets/phase3g/sources/GHOST/src/compressor/base.py','results/phase3g/calibration-v1/ghost-windows.json'],spec={'algorithm':'released primary ghost2, H1 per-sample product'});tree=ast.parse((ROOT/source).read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DiagonalStats');scope={'torch':torch};exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/source),'exec',flags=__future__.annotations.compiler_flag),scope);Stats=scope['DiagonalStats'];_,prune=author_components();master=load_model(cfg['model']).requires_grad_(False);docs=rows(data);windows=json.loads((ROOT/'results/phase3g/calibration-v1/ghost-windows.json').read_text());maps={};checks=[];guard=Guard()
 for rank in (112,96,64,32):
  model=copy.deepcopy(master);coords=[];scores=[]
  for i,l in enumerate(model.backbone.layers):
   m=l.mixer;stats=Stats(1,128,'cuda');reference_states=[]
   for k in range(0,128,8):
    guard.check();ids=torch.tensor([docs[d]['tokens'][o:o+128] for d,o in windows[k:k+8]],device='cuda');box={};handle=m.register_forward_pre_hook(lambda mod,args:box.update({'h':args[0].detach()}));model(ids);handle.remove();x,b,c,dt=coefficients(m,box['h']);s=x.new_zeros(8,m.nheads,m.headdim,128)
    for t in range(128):
     s=s*torch.exp(dt[:,t]*(-m.A_log.float().exp()))[:,:,None,None]+(dt[:,t,:,None,None]*x[:,t,:,:,None])*b[:,t,None,None,:];stats.update_out(c[:,t:t+1].unsqueeze(2));stats.update_in(s[:,None,None],None)
     if rank==112 and i==0 and k==0:reference_states.append(s.clone())
    if k==0:
     native=InferenceParams(256,8);m(box['h'],inference_params=native);checks.append({'rank':rank,'layer':i,'native_state':assert_close(s,native.key_value_memory_dict[i][1],TOL)})
     if reference_states:
      independent=Stats(1,128,'cuda');independent.update_out(c.unsqueeze(2));independent.update_in(torch.stack(reference_states,dim=1).unsqueeze(2),None);checks.append({'official_whole_batch_vs_streamed':assert_close(stats.E_metric,independent.E_metric,TOL)});del independent,reference_states;reference_states=[]
   score=torch.sqrt(stats.E_metric+1e-10);threshold=score.flatten().sort().values[128-rank];mask=score>=threshold;keep=mask[0].nonzero().flatten().tolist();assert len(keep)==rank;coords.append(keep);scores.append(score[0].cpu().tolist());w=m.d_ssm;view=lambda j:types.SimpleNamespace(weight=m.in_proj.weight[j:j+128],bias=None if m.in_proj.bias is None else m.in_proj.bias[j:j+128]);prune(types.SimpleNamespace(results_logger=types.SimpleNamespace(save_mask=lambda m:None)),m,view(2*w),view(2*w+128),mask,w,1,128);print('primary GHOST2',rank,i,flush=True);write(out/'checks.json',checks)
  maps[str(rank)]={'coordinates':coords,'scores':scores};write(out/'mappings.json',maps);del model;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','official_commit':'7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e','algorithm':'author primary ghost2 sqrt(sum(H*C)^2), default horizon1','sequential':True,'processed_tokens':16384,'distinct_source_tokens':4096,'scope':'Unmodified author DiagonalStats and soft-pruning function, time-streamed accumulation independently checked against one whole author batch. FP32/state-spaces two-stream adapter and new calibration source differ from official original environment. Legacy ghost remains separate; hard Native physical extraction is independently gated.'});seal(out)
if __name__=='__main__':main()
