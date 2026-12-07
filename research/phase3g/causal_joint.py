"""Bounded coverage diagnostic: all-layer/group subspaces, no new role discovery claim."""
import argparse,hashlib
from common import *
from state_runtime import *
from selection import calibration
from memory_dynamic import answer
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/memory-discovery.jsonl';cfg,out=init(a.output,[data,'results/phase3g/causal-pilot-v1/seal.json','results/phase3g/calibration-v1/bases.pt']);master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);bases=calibration();source=[r for r in rows(data) if r['facts']==4 and r['delay']==128];families=sorted({r['family_id'] for r in source})[:4];original=json.loads((ROOT/'results/phase3g/causal-pilot-v1/gates.json').read_text());accepted={(r['family_id'],r['task']) for r in original if r['pass'] and r['site']=='prequery'};records=[];gates=[];guard=Guard();groups={'early8':range(8),'middle8':range(8,16),'late8':range(16,24),'all24':range(24)}
 for task in ('color','direction'):
  for fam in families:
   if (fam,task) not in accepted:continue
   clean,bad=sorted([r for r in source if r['family_id']==fam and r['task']==task],key=lambda r:r['variant']);ci=torch.tensor(clean['tokens'],device='cuda')[None];bi=torch.tensor(bad['tokens'],device='cuda')[None];end=clean['query_start'];assert end==bad['query_start'];bc={**clean,'counterfactual_token':bad['target_token']};cs=StateSession(full);bs=StateSession(full);cs.feed(model,ci[:,:end]);bs.feed(model,bi[:,:end]);post=bi[:,end:];by=master(bi).logits[:,-1:];hy=master(torch.cat((ci[:,:end],post),1)).logits[:,-1:];noop=bs.branch();ny=noop.feed(model,post)[:,-1:];pos=cs.branch();py=pos.feed(model,post)[:,-1:];check=[compare(ny,by,TOL),compare(py,hy,TOL)];ok=all(r['pass'] for r in check);gates.append({'family_id':fam,'task':task,'pass':ok,'checks':check});write(out/'gates.json',gates)
   if not ok:continue
   gen=torch.Generator(device='cuda').manual_seed(int(hashlib.sha256((fam+task).encode()).hexdigest()[:8],16))
   for group,layers in groups.items():
    for rank in (32,96,128):
     for kind in ('clean','random-norm'):
      guard.check();branch=bs.branch();norm=0;values=0
      for i in layers:
       q=bases['q_dt'][i][:,:rank].to('cuda');d=(cs.cache[i][1]-bs.cache[i][1])@q
       if kind=='random-norm':z=torch.randn(d.shape,device='cuda',generator=gen);d=z*(d.norm()/z.norm().clamp_min(1e-30))
       branch.cache[i][1].add_(d@q.T);norm+=float(d.double().square().sum());values+=d.numel()
      y=branch.feed(model,post)[:,-1:];records.append({'family_id':fam,'task':task,'site':'prequery','group':group,'rank':rank,'kind':kind,'state_values':values,'norm_squared':norm,'baseline':answer(by,bc),'clean_hybrid_reference':answer(hy,bc),**answer(y,bc)});write(out/'rows.json',records)
   for component in ('conv_only','ssm_and_conv'):
    branch=bs.branch()
    for i in range(24):
     branch.cache[i][0].copy_(cs.cache[i][0])
     if component=='ssm_and_conv':branch.cache[i][1].copy_(cs.cache[i][1])
    y=branch.feed(model,post)[:,-1:];records.append({'family_id':fam,'task':task,'site':'prequery','group':'all24','rank':None,'kind':component,'baseline':answer(by,bc),'clean_hybrid_reference':answer(hy,bc),**answer(y,bc)});write(out/'rows.json',records)
 write(out/'summary.json',{'status':'PASS' if all(r['pass'] for r in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(records),'scope':'Post-pilot coverage diagnostic, original accepted discovery families only, no independent confirmation. Eight-layer groups equal structural size; rank and all24 comparisons have different intervention budgets. Same actual corrupted query suffix, clean donors Oracle, random norm matched within each layer/rank/group. Cannot claim general causal roles from six families.'});seal(out)
if __name__=='__main__':main()
