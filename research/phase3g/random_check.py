"""Investigate the bad pre-fixed random map on its worst discovery document, not tune it."""
import argparse,json,gc
from common import *
from selection import build,calibration
from state_runtime import *
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();source='results/phase3g/discovery-v1/rows.json';data='results/phase3g/data-v2/language-discovery.jsonl';cfg,out=init(a.output,[source,'results/phase3g/discovery-v1/seal.json',data,'results/phase3g/calibration-v1/bases.pt']);records=json.loads((ROOT/source).read_text());name='random-96-1207093';observed=max((r for r in records if r['model']==name and r['task']=='wiki'),key=lambda r:r['nll']);row=next(r for r in rows(data) if r['id']==observed['id']);master=load_model(cfg['model']).requires_grad_(False);native,_,desc=build(master,name);model=attach_state(master);full=make_tiers(model);eye=torch.eye(128,device='cuda');tiers=[t.share_q(eye[:,c]) for t,c in zip(full,desc['coordinates'])];ids=torch.tensor(row['tokens'],device='cuda')[None];a_native=native(ids).logits;s=StateSession(tiers);b=s.feed(model,ids);cross=compare(a_native,b,TOL);assert cross['pass'],'Random anomaly not independently reproduced';write(out/'summary.json',{'status':'PASS','model':name,'worst_discovery_id':row['id'],'original_nll':observed['nll'],'native_nll':stats(a_native,row)['nll'],'independent_projected_path_nll':stats(b,row)['nll'],'logits_gate':cross,'state_energy_retained_by_layer':[float(e[c].sum()/e.sum()) for e,c in zip(calibration()['state_energy'],desc['coordinates'])],'scope':'Worst-case diagnosis selected from discovery only. Agreement excludes this physical-coordinate implementation mismatch on this input; it does not prove the cause or generalize random-seed variance. All three fixed maps remain reported.'});seal(out)
if __name__=='__main__':main()
