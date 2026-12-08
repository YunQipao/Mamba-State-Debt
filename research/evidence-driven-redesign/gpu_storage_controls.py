"""Simple offload/INT8 strong controls; NLL proxy is not memory noninferiority."""
import sys,signal,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'research/phase3i'))
from icommon import *
from iruntime import *
from gpu_pilot import tm

def main():
 signal.alarm(900);parser=argparse.ArgumentParser();parser.add_argument('--output',default='results/private/evidence-driven-redesign/storage-controls-v1');args=parser.parse_args();data='results/phase3i/data-v1/language-confirmation370.jsonl';extra=[str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.json')]+[data];cfg,out=init(args.output,extra,spec={'phase':'evidence-driven-redesign','scope':'strong mechanism controls, not Quamba2 reproduction or task quality qualification'});master=load_model('mamba2-130m').requires_grad_(False);model=attach_state(master);tiers=make_tiers(model);bank=rows(data);s=StateSession(tiers);ids=torch.tensor([bank[0]['tokens'][:128]+bank[1]['tokens'][128:153]],device='cuda');s.feed(model,ids[:,:144]);base=s.branch();full=base.feed(model,ids[:,144:152]);payload={};host={}
 for i,(c,v) in s.cache.items():
  scale=v.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127;q=(v/scale).round().clamp(-127,127).to(torch.int8);payload[i]=(c.clone(),q,scale);host[i]=tuple(t.detach().to('cpu').pin_memory() for t in (c,v))
 def quant():
  r=StateSession(tiers);r.params.seqlen_offset=s.offset;r.params.key_value_memory_dict={i:(c.clone(),q.float()*scale) for i,(c,q,scale) in payload.items()};return r
 def offload():
  r=StateSession(tiers);r.params.seqlen_offset=s.offset;r.params.key_value_memory_dict={i:tuple(t.to('cuda',non_blocking=True) for t in pair) for i,pair in host.items()};return r
 records=[]
 for name,fn in [('INT8-row-mechanism',quant),('CPU-pinned-offload',offload)]:
  r=fn();y=r.feed(model,ids[:,144:152]);quality=losses(y,ids[0,145:153],full)['8'];checks=check_pairs(r,base)
  if name.startswith('CPU'):assert all(c['pass'] for c in checks)
  fn();times=[]
  for _ in range(9):_,t=tm(fn);times.append(t)
  gpu=sum(t.numel()*t.element_size() for v in payload.values() for t in v) if name.startswith('INT8') else 0;cpu=sum(t.numel()*t.element_size() for v in host.values() for t in v) if name.startswith('CPU') else 0
  records.append({'name':name,'single_branch_persistent_GPU_bytes':gpu,'single_branch_persistent_CPU_bytes':cpu,'restore_workspace_bytes':cache_bytes(s),'restore_seconds':times,'post8_nll_proxy':quality,'state_checks_diagnostic_not_INT8_acceptance':checks,'scope':'One engineering branch, no recall/free-generation NI; full weight/model/working space common. Pinned CPU is storage relocation, not total-byte reduction. INT8 loss not tested against exact-state tol and not called function-qualified.'})
 write(out/'rows.json',records);finish(out,{'status':'PASS_CPU_EXACT_INT8_APPROX_UNQUALIFIED','rows':len(records),'scope':'Cost and one-branch quality proxy; no deployable frontier without independent memory quality gate.'})
if __name__=='__main__':main()
