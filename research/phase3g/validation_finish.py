"""Continue only missing negatives after immutable eight passed original controls."""
import argparse,json
from common import *
from state_runtime import *
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();old='results/phase3g/validation-v1';data='results/phase3g/data-v2/language-calibration.jsonl';cfg,out=init(a.output,[old+'/rows.json',old+'/provenance.json',data,'results/phase3g/calibration-v1/ghost-mappings.json'],spec={'inherited_controls':old,'scope':'Original eight Native/FP64 controls inherited, only missing negative/no-op checks execute now'});rec=json.loads((ROOT/old/'provenance.json').read_text());runtime='research/phase3g/state_runtime.py';assert rec['artifact_sha256'][runtime]['sha256']==sha(ROOT/runtime),'Do not inherit against a changed runtime';records=json.loads((ROOT/old/'rows.json').read_text());assert len(records)==8 and all(r['pass'] for r in records)
 for r in records:r['source_run']=old
 master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);ids=torch.tensor(rows(data)[0]['tokens'][:257],device='cuda')[None];s=StateSession(full);s.feed(model,ids);wrong=compare(s.cache[0][1].roll(1,-1),s.cache[0][1],TOL);assert not wrong['pass'],'Wrong coordinate negative undetected'
 prefix=StateSession(full);prefix.feed(model,ids[:,:128]);good=prefix.branch();gy=good.feed(model,ids[:,128:129]);missing=prefix.branch()
 for pair in missing.cache.values():pair[0].zero_()
 negative=compare(missing.feed(model,ids[:,128:129]),gy,TOL);assert not negative['pass'],'Missing Conv history undetected';positive=prefix.branch();check=compare(positive.feed(model,ids[:,128:129]),gy,TOL);records.append({'test':'zero_interval_no_switch','pass':check['pass'],'checks':[check],'source_run':a.output})
 coords=json.loads((ROOT/'results/phase3g/calibration-v1/ghost-mappings.json').read_text())['96']['coordinates'];eye=torch.eye(128,device='cuda');ct=[t.share_q(eye[:,v]) for t,v in zip(full,coords)];restored=transform(transform(prefix,ct),full)
 write(out/'rows.json',records);write(out/'negative.json',{'wrong_coordinate_detected':True,'missing_conv_detected':True,'drop_expand_gap0_error':errors(restored.cache[0][1],prefix.cache[0][1]),'scope':'Project/drop/expand loses prefix complement even at zero skipped tokens; separate from gap-induced debt.'});write(out/'summary.json',{'status':'PASS' if all(r['pass'] for r in records) else 'BLOCKED','tests':len(records),'passed':sum(r['pass'] for r in records),'inherited_eight_controls':old,'original_failure':'Negative test tried to assign into a cache tuple; no numerical failure or changed tolerance'});seal(out)
if __name__=='__main__':main()
