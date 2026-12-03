"""Family-clustered recall statistics; no model or CUDA imports."""
import numpy as np

def cluster_ci(values,seed=20261203,count=2000):
 x=np.asarray(values,dtype=np.float64);rng=np.random.default_rng(seed);means=np.array([x[rng.integers(0,len(x),len(x))].mean() for _ in range(count)]);return np.quantile(means,[.025,.975]).tolist()

def summarize(rows,cfg):
 out={};base={r['id']:r for r in rows if r['strategy']=='full'}
 cells=sorted({(r['facts'],r['context_tokens']) for r in rows})
 for strategy in sorted({r['strategy'] for r in rows}):
  for cell in cells:
   rs=[r for r in rows if r['strategy']==strategy and (r['facts'],r['context_tokens'])==cell];families={}
   for r in rs:families.setdefault(r['family_id'],[]).append(r)
   assert all(len(v)==2 and {r['variant'] for r in v}=={0,1} for v in families.values())
   av=[np.mean([r['correct'] for r in v]) for v in families.values()];delta=[np.mean([r['correct']-base[r['id']]['correct'] for r in v]) for v in families.values()]
   item={'families':len(families),'rows':len(rs),'four_label_accuracy':float(np.mean(av)),'accuracy_ci95_family_bootstrap':cluster_ci(av,count=cfg['bootstrap_resamples']),'paired_delta_accuracy_ci95':cluster_ci(delta,count=cfg['bootstrap_resamples']),'pair_both_correct':float(np.mean([all(r['correct'] for r in v) for v in families.values()])),'unrestricted_next_token_accuracy':float(np.mean([r['unrestricted_correct'] for r in rs])),'answer_nll_full_vocabulary':float(np.mean([r['answer_nll'] for r in rs])),'continuation_nll_window':1,'visible_value_guess':1/cell[0],'uniform_four_label_chance':.25,'last_value_heuristic_accuracy':float(np.mean([r['last_value_correct'] for r in rs])),'wrong_label_control_accuracy':float(np.mean([r['wrong_label_correct'] for r in rs])),'kl_four_label_full_to_candidate':float(np.mean([r.get('kl_four_label',0) for r in rs])),'top1_four_label_agreement':float(np.mean([r['prediction_index']==base[r['id']]['prediction_index'] for r in rs]))}
   if strategy=='full':
    null=[np.mean([r['null_correct'] for r in v]) for v in families.values()];gain=[a-b for a,b in zip(av,null)];item.update(unanswerable_query_accuracy=float(np.mean(null)),paired_gain_over_null_ci95=cluster_ci(gain,count=cfg['bootstrap_resamples']))
   out[f'{strategy}/facts{cell[0]}/context{cell[1]}']=item
 return out

