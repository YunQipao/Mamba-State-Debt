import argparse,gc,time
from common import *
from shared_layout import *
from phase3a_dynamic import Session,make_plan
from phase3b0r_packed import PackedSession,attach,pack_model
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/wiki-calibration.jsonl';cfg,out=init(a.output,[data]);guard=Guard();master=load_model(cfg['model']).requires_grad_(False);order=orders(cfg['model']);ids=torch.tensor(rows(data)[0]['tokens'][:161],device='cuda')[None]
 expected=master(ids).logits;reordered=copy.deepcopy(master);reorder(reordered,order);checks=[]
 checks.append({'check':'synchronized_full_permutation','errors':assert_close(reordered(ids).logits,expected,TOL)})
 wrong=copy.deepcopy(master)
 with torch.no_grad():wrong.backbone.layers[0].mixer.out_proj.weight.copy_(wrong.backbone.layers[0].mixer.out_proj.weight.flip(1))
 bad=errors(wrong(ids).logits,expected);checks.append({'check':'wrong_index_negative','detected':bad['relative_l2']>TOL['relative_l2'],'errors':bad});assert checks[-1]['detected'];del wrong
 attach(reordered);full=make_plan(reordered)
 for k in (24,20,12):
  guard.check();sel={i:sorted(order[i][:k]) for i in range(24)};reference=physical_selection(master,sel);bind(reordered,[k]*24)
  actual=PackedSession(1024,full);cache=InferenceParams(1024,1);ref=reference(ids[:,:128],inference_params=cache).logits;result=actual.feed(reordered,ids[:,:128],last_only=False);checks.append({'check':'physical_prefix_view_prefill','heads':k,'errors':assert_close(result,ref,TOL)})
  for j,t in enumerate(ids[:,128:].split(1,dim=1)):
   cache.seqlen_offset=128+j;ref=reference(t,inference_params=cache).logits;result=actual.feed(reordered,t);checks.append({'check':'physical_prefix_view_step','heads':k,'step':j,'errors':assert_close(result,ref,TOL)})
  # Reference physical extraction sorted original IDs; shared view order follows ranking.
  for i,(cv,ss) in actual.cache.items():
   sortedids=sel[i];perm=torch.tensor([sortedids.index(h) for h in order[i][:k]],device='cuda');channels=(perm[:,None]*64+torch.arange(64,device='cuda')).flatten();bc=torch.arange(k*64,k*64+256,device='cuda');cvid=torch.cat((channels,bc))
   checks.append({'check':'cache_layout','heads':k,'layer':i,'conv':assert_close(cv,cache.key_value_memory_dict[i][0].index_select(1,cvid),TOL),'ssm':assert_close(ss,cache.key_value_memory_dict[i][1].index_select(1,perm),TOL)})
  storage=storage_report(reordered);assert all(v['in_alias'] and v['out_alias'] and v['conv_alias'] for v in storage['views']);write(out/f'storage-{k}.json',storage);write(out/'checks.json',checks)
  # Branch/reset isolation.
  branch=actual.branch();before=actual.cache[0][1].clone();branch.cache[0][1].zero_();assert torch.equal(actual.cache[0][1],before)
  del reference,cache,actual,branch;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','checks':len(checks),'scope':'FP32 sync full permutation; physical static prefix views, 128 prefill+33 native steps, all Conv/SSM layouts; branch isolation and wrong-index negative.'});seal(out)
if __name__=='__main__':main()
