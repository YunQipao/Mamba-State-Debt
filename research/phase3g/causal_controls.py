"""Missing effect-size accounting for original causal positives; no intervention resweep."""
import argparse
from common import *
from state_runtime import *
from gate import compare
from memory_dynamic import answer

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/memory-discovery.jsonl';cfg,out=init(a.output,[data,'results/phase3g/causal-pilot-v1/seal.json']);master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);source=[r for r in rows(data) if r['facts']==4 and r['delay']==128];families=sorted({r['family_id'] for r in source})[:4];original=json.loads((ROOT/'results/phase3g/causal-pilot-v1/gates.json').read_text());accepted={(r['family_id'],r['task'],r['site']) for r in original if r['pass']};records=[];gates=[];guard=Guard()
 for task in ('color','digit','direction'):
  for fam in families:
   clean,bad=sorted([r for r in source if r['task']==task and r['family_id']==fam],key=lambda r:r['variant']);ci=torch.tensor(clean['tokens'],device='cuda')[None];bi=torch.tensor(bad['tokens'],device='cuda')[None];bc={**clean,'counterfactual_token':bad['target_token']};cy=master(ci).logits[:,-1:];by=master(bi).logits[:,-1:]
   for site,boundary in [('write',clean['value_position']+1),('transmit',clean['facts_end']),('prequery',clean['query_start']),('readout',len(clean['tokens'])-1)]:
    if (fam,task,site) not in accepted:continue
    guard.check();cs=StateSession(full);bs=StateSession(full);cs.feed(model,ci[:,:boundary]);bs.feed(model,bi[:,:boundary]);suffix=bi[:,boundary:];noop=bs.branch();ny=noop.feed(model,suffix)[:,-1:];donor=cs.branch();dy=donor.feed(model,suffix)[:,-1:];hy=master(torch.cat((ci[:,:boundary],suffix),1)).logits[:,-1:];checks=[compare(ny,by,TOL),compare(dy,hy,TOL)];ok=all(c['pass'] for c in checks);gates.append({'family_id':fam,'task':task,'site':site,'pass':ok,'checks':checks});write(out/'gates.json',gates)
    if ok:records.append({'family_id':fam,'task':task,'site':site,'clean':answer(cy,bc),'corrupt':answer(by,bc),'noop':answer(ny,bc),'all_layers_ssm_and_conv_oracle':answer(dy,bc),'native_hybrid':answer(hy,bc),'scope':'Clean prefix + actual corrupted suffix; early-site donor may not imply full-clean answer after remaining corrupt partner facts.'});write(out/'rows.json',records)
 write(out/'summary.json',{'status':'PASS' if all(r['pass'] for r in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(records),'scope':'Only previously accepted causal cells; original rejected cells remain rejected, no original effects overwritten. Full donor/no-op effect sizes complement original numerical controls.'});seal(out)
if __name__=='__main__':main()
