"""Review completed failed-merge checkpoint; never retrain or repair original seal."""
import argparse
from common import *
from selection import head_selection
from training import add_adapters,restore_trainable,merge
from quality import gate_native

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();name='aux-joint-lm-1207094';original='results/phase3g/'+name;data='results/phase3g/data-v2/language-validation.jsonl';cfg,out=init(a.output,[data,*[original+'/'+f for f in ('provenance.json','best.pt','steps.jsonl','validation.json')]]);assert not (ROOT/original/'seal.json').exists(),'Original partial must remain partial';ck=torch.load(ROOT/original/'best.pt',map_location='cpu',weights_only=False);model=physical_selection(load_model(cfg['model']).requires_grad_(False),head_selection('joint',20));add_adapters(model,8,16);restore_trainable(model,ck['trainable']);ids=torch.tensor(rows(data)[0]['tokens'],device='cuda')[None];before=model(ids).logits;merge(model);after=model(ids).logits
 try:metric={**assert_close(after,before,TOL),'pass':True}
 except AssertionError:metric={**errors(after,before),'pass':False}
 assert not metric['pass'],'Review did not reproduce original merge failure; stop for investigation, do not relabel';gate=gate_native(model,rows(data)[0]);steps=rows(original+'/steps.jsonl');assert len(steps)==128;write(out/'summary.json',{'status':'REVIEWED_NUMERICAL_REJECTION','rejected_runs':[name],'original_source_git':json.loads((ROOT/original/'provenance.json').read_text())['git_commit'],'original_completion_seal_present':False,'training_steps_completed':len(steps),'natural_prediction_tokens':sum(r['natural_tokens'] for r in steps),'memory_prediction_tokens':sum(r['memory_tokens'] for r in steps),'merge':metric,'merged_native_gate':gate,'scope':'Fresh inference-only companion on original best.pt reproduces merge failure with original assert_close and tolerance. Original partial provenance, steps/checkpoint and missing seal untouched. No seed substitution, no quality evaluation for rejected model.'});seal(out)
if __name__=='__main__':main()
