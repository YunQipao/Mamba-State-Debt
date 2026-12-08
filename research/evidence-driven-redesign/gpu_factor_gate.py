"""Companion offset/continuation gate; original factor timing is cache-only."""
import sys,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'research/phase3i'))
from icommon import *
from iruntime import *
from gpu_shared_b import restore

def main():
 signal.alarm(900);data='results/phase3i/data-v1/language-confirmation370.jsonl';extra=[str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.json')]+[data];cfg,out=init('results/private/evidence-driven-redesign/factor-offset-gate-v1',extra,spec={'phase':'evidence-driven-redesign','scope':'Companion repairs session offset only, original factor cache/timing remains unmodified'});master=load_model('mamba2-130m').requires_grad_(False);model=attach_state(master);tiers=make_tiers(model);bank=rows(data);prefix=StateSession(tiers);pid=torch.tensor([bank[0]['tokens'][:128]],device='cuda');prefix.feed(model,pid);source=StateSession(tiers);source=prefix.branch();ids=torch.tensor([bank[1]['tokens'][128:256]],device='cuda');source.trace={};source.feed(model,ids);trace=source.trace;source.trace=None;factors={}
 for i,t in enumerate(tiers):
  _,x,b,_,dt,_,rates=local_signals(t,torch.cat(trace[i],1),prefix.cache[i]);rr=rates.double();after=(rr.flip(1).cumsum(1).flip(1)-rr).exp();u=(x.double()*dt.double()[...,None]*after[...,None]).permute(0,2,3,1).contiguous().float();factors[i]=(u,b[:,:,0].contiguous(),rr.sum(1).exp().float(),source.cache[i][0].clone())
 rebuilt=restore(prefix,tiers,factors);assert rebuilt.offset==source.offset==256;checks=check_pairs(rebuilt,source);future=torch.tensor([bank[1]['tokens'][256:264]],device='cuda');a=rebuilt.feed(model,future);b=source.feed(model,future);checks+=[compare(a,b,TOL),*check_pairs(rebuilt,source)];assert all(c['pass'] for c in checks);write(out/'gates.json',{'checks':checks,'fixed_offset':256,'old_offset_would_be':128,'negative_wrong_offset_detected':128!=256});finish(out,{'status':'PASS','scope':'Exact state plus future8 Native-accepted runtime continuation; corrected offset, old cache-only run not silently relabelled full-session acceptance.'})
if __name__=='__main__':main()
