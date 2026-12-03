"""Regression checks for historical leakage and prediction-position errors."""
import argparse,json,math
from pathlib import Path
import torch
from benchmark import wiki_metrics,load_rows
from runtime import write_json
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); args=p.parse_args(); roles=[load_rows(x) for x in ['calibration','validation','test']]
for key in ['document_sha256','token_sha256']:
    sets=[{r[key] for r in rs} for rs in roles]
    assert all(not(sets[i]&sets[j]) for i in range(3) for j in range(i))
    assert all(len(s)==len(rs) for s,rs in zip(sets,roles))
smoke_w=load_rows('smoke_wikitext'); smoke_l=load_rows('smoke_lambada')
for key in ['document_sha256','token_sha256']:
    assert not {r[key] for r in smoke_w}.intersection({r[key] for rs in roles for r in rs})
assert not {r['document_sha256'] for r in smoke_l}&{r['document_sha256'] for r in load_rows('lambada')}
lamb={r['document_sha256'] for r in load_rows('lambada')}; assert not lamb.intersection({r['document_sha256'] for rs in roles for r in rs})
# Position0 predicts token1, position1 predicts token2; unused final logits
# must never enter NLL/continuation. Expected last prediction is -log(.8).
y=torch.log(torch.tensor([[[.25,.75],[.8,.2],[.99,.01]]],dtype=torch.float32)); ids=torch.tensor([[0,1,0]])
r=wiki_metrics(y,y,ids,1); assert abs(r['nll']-(-math.log(.75)-math.log(.8))/2)<1e-6; assert abs(r['continuation_nll']+math.log(.8))<1e-6; assert abs(r['kl_full_to_baseline'])<1e-7; assert r['top1_agreement']==1
write_json(args.output,{'status':'PASS','split_counts':[len(x) for x in roles],'exact_document_overlap':0,'token_window_overlap':0,'lambada_document_overlap':0,'smoke_quarantined_counts':[len(smoke_w),len(smoke_l)],'smoke_formal_overlap':0,'metric_prediction_alignment':'PASS','near_duplicate_or_pretraining_overlap':'not established'})
