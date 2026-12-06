"""Does query readout saliency identify stored-history dependence? Discovery only.

Same selected Head groups, independently erase SSM / Conv / both before query.
This is distinct from post-norm gating and cannot by itself prove gate-rank reversal.
"""
import argparse,gc
from common import *
from transformers import AutoTokenizer
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2';cfg,out=init(a.output,[data+'/wiki-discovery.jsonl',data+'/recall-discovery.jsonl','results/phase3e/importance-v1/scores.json']);model=load_model(cfg['model']).requires_grad_(False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);score=json.loads((ROOT/'results/phase3e/importance-v1/scores.json').read_text());guard=Guard();groups=[]
 for i in (0,12,23):
  lang=sorted(range(24),key=lambda h:score['language'][i][h]);mem=sorted(range(24),key=lambda h:score['memory'][i][h]);contrast=sorted(range(24),key=lambda h:mem.index(h)-lang.index(h));groups.extend([(f'layer{i}-memory_high_language_low',i,contrast[-2:]),(f'layer{i}-language_high_memory_low',i,contrast[:2])])
 samples=rows(data+'/wiki-discovery.jsonl')+[r for r in rows(data+'/recall-discovery.jsonl') if r['delay_inserted_tokens']==128];records=[]
 for r in samples:
  guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None]
  if r['task']=='wiki':boundary=480;continuation=ids[:,480:512];targets=ids[0,481:513]
  else:
   text=tok.decode(r['tokens']);before,query=text.rsplit('\n\n',1);qt=tok.encode('\n\n'+query,add_special_tokens=False);assert r['tokens'][-len(qt):]==qt;boundary=len(r['tokens'])-len(qt);continuation=ids[:,boundary:];targets=None
  initial=InferenceParams(2048,1);model(ids[:,:boundary],inference_params=initial);initial.seqlen_offset=boundary
  for name,layer,heads,which in [('full',None,[],None)]+[(n,i,h,w) for n,i,h in groups for w in ('ssm','conv','both')]:
   cache=InferenceParams(2048,1);cache.seqlen_offset=boundary;cache.key_value_memory_dict={i:tuple(t.clone() for t in v) for i,v in initial.key_value_memory_dict.items()}
   if layer is not None:
    if which in ('ssm','both'):cache.key_value_memory_dict[layer][1].index_fill_(1,torch.tensor(heads,device='cuda'),0)
    if which in ('conv','both'):cache.key_value_memory_dict[layer][0].index_fill_(1,torch.tensor([h*64+j for h in heads for j in range(64)],device='cuda'),0)
   ys=[]
   for token in continuation.split(1,dim=1):ys.append(model(token,inference_params=cache,num_last_tokens=1).logits[0,0]);cache.seqlen_offset+=1
   y=torch.stack(ys).float()
   metric={'nll':float(nn.functional.cross_entropy(y,targets))} if targets is not None else {'answer_nll':float(-y[-1].log_softmax(-1)[r['target_token']]),'correct':int(int(y[-1].argmax())==r['target_token'])}
   records.append({'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'intervention':name,'state_component':which,'layer':layer,'heads':heads,'boundary':boundary,'query_steps':len(continuation[0]),**metric})
  write(out/'rows.json',records);print('state erasure',r['id'],flush=True);del initial,cache;gc.collect()
 write(out/'summary.json',{'status':'PASS','rows':len(records),'scope':'Discovery8 language docs W32 and16 recall families at inserted128. SSM-only/Conv-only/both zero from Full checkpoint before query, Full width throughout. Distinct from gate intervention; causal state dependence diagnostic, not a new ranking confirmation.'});seal(out)
if __name__=='__main__':main()
