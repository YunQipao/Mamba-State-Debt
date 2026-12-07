"""Unique-input diagnostic costs; never multiply cloned strategy rows into runtime."""
import argparse,json,hashlib,statistics,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();result=[]
 for run in ('confirmation-history-v1','secondary-history-v1'):
  source=ROOT/'results/phase3h'/run/'rows.json';rr=json.loads(source.read_text());idx={}
  for r in rr:
   if r['id'] in idx:
    assert all(r[k]==idx[r['id']][k] for k in ('diagnostic_checkpoint_clone_seconds','diagnostic_full_gap_scan_seconds','diagnostic_local_replay_seconds'))
   else:idx[r['id']]=r
  summary={'run':run,'rows':len(rr),'unique_inputs':len(idx),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'timers':{},'storage_by_strategy':{}}
  for k in ('diagnostic_checkpoint_clone_seconds','diagnostic_full_gap_scan_seconds','diagnostic_local_replay_seconds'):
   v=[r[k] for r in idx.values()];summary['timers'][k]={'median_seconds':statistics.median(v),'mean_seconds':statistics.mean(v),'unique_measured_sum_seconds':sum(v),'min_seconds':min(v),'max_seconds':max(v)}
  for method in sorted({r['strategy'] for r in rr}):
   aa=[r for r in rr if r['strategy']==method];summary['storage_by_strategy'][method]={k:{'min':min(r[k] for r in aa),'max':max(r[k] for r in aa)} for k in ('active_cache_bytes','dormant_bytes','checkpoint_bytes','local_input_bytes','token_log_bytes','fixed_full_basis_bytes')}
  # Original generic row fields under-report the partial/Oracle information needs.
  # Derive the minimum partial input history from the actually used35-token span,
  # and disclose that the diagnostic process itself retained the whole trace.
  local={r['id']:r for r in rr if r['strategy']=='local_exact'}
  partial_bytes=[int(local[k]['local_input_bytes']*min(local[k]['gap_tokens'],35)/local[k]['gap_tokens']) for k in idx]
  summary['corrected_information_requirements']={'partial32_zero_start':{'minimum_recent_layer_input_bytes':{'min':min(partial_bytes),'max':max(partial_bytes)},'actual_diagnostic_kept_full_trace':True,'raw_zero_local_input_field_incomplete':True,'initial_ssm':'zero after3-token Conv warmup, not an exact recovery'},'gap_writes_only_oracle':{'raw_zero_auxiliary_fields_are_not_a_cost_measurement':True,'needs':['Full local checkpoint','actual per-layer gap input trace','exact local replay','prefix complement and decay information'],'deployable_zero_cost':False}}
  result.append(summary)
 out=ROOT/a.output;assert not out.exists();out.write_text(json.dumps({'runs':result,'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'scope':'Repeated strategy/query copies of each diagnostic timer counted once per actual input. No deployment E2E/tokens-per-second estimate: full Oracle/trace/readout work differs from optimized serving; diagnostic process peak separately includes all references. Active cache is during gap; lifted Full query cache, conversion peak, model/Q and workspace must be counted separately. Dormant retains all memory, checkpoint and logs are additional.'},indent=2)+'\n');print(json.dumps([{'run':r['run'],'unique_inputs':r['unique_inputs'],'timers':r['timers']} for r in result],indent=2))
if __name__=='__main__':main()
