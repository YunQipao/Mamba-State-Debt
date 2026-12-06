"""Full new discovery negative-control coverage; one family is not a benchmark."""
import argparse
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/recall-discovery.jsonl';cfg,out=init(a.output,[data]);model=load_model(cfg['model']).requires_grad_(False);guard=Guard();records=[]
 for r in rows(data):
  guard.check()
  for null in (False,True):
   rr={**r,'tokens':r['null_tokens'] if null else r['tokens']};y=model(torch.tensor(rr['tokens'],device='cuda')[None]).logits;records.append({'id':r['id'],'family_id':r['family_id'],'delay':r['delay_inserted_tokens'],'null':null,**stats(y,rr)})
 write(out/'rows.json',records);summary=[]
 for d in (32,128,512):
  full=[r['correct'] for r in records if r['delay']==d and not r['null']];null=[r['correct'] for r in records if r['delay']==d and r['null']];summary.append({'delay':d,'full_accuracy':sum(full)/len(full),'null_accuracy':sum(null)/len(null),'competence_pass':sum(full)/len(full)>=.4 and (sum(full)-sum(null))/len(full)>=.1})
 write(out/'summary.json',{'status':'PASS' if all(r['competence_pass'] for r in summary) else 'CAPABILITY_FAILED','families':16,'delays':summary,'scope':'Full/absent-key negative over ALL16 discovery families; fixes inadequate original first-family-only negative coverage.'});seal(out)
if __name__=='__main__':main()
