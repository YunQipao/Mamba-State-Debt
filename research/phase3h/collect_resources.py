"""Account all worker attempts and actual conditional benchmark cells, including failures."""
import argparse,json,hashlib,subprocess,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def bootstrap_ratio(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);assert len(a)==len(b)==9;rng=np.random.default_rng(1207108);idx=rng.integers(0,9,(10000,9));r=1-b[idx].mean(1)/a[idx].mean(1);return {'mean_request_improvement':float(1-b.mean()/a.mean()),'ci95':[float(np.quantile(r,.025)),float(np.quantile(r,.975))],'repeats':9,'scope':'Matched workload repeat indices, same-process variability only, no cross-process/machine confidence claim.'}
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();base=ROOT/'results/phase3h';events={};telemetry=[]
 for p in base.rglob('events.jsonl'):
  for line in p.read_text().splitlines():
   r=json.loads(line);events[(r['event'],r.get('unix_time'),r.get('output'))]=r
 for p in base.glob('queue-*/telemetry.jsonl'):
  telemetry.extend(json.loads(line) for line in p.read_text().splitlines())
 exits=[r for r in events.values() if r['event']=='exit'];starts=[r for r in events.values() if r['event']=='start'];wall=sum(r['seconds'] for r in exits);assert wall<=21600,'Exceeded six-hour worker budget';bench=[];failed=[]
 for p in sorted(base.glob('performance-*-v[0-9]*')):
  if not (p/'seal.json').exists():failed.append({'directory':str(p.relative_to(ROOT)),'status':'INCOMPLETE_OR_NUMERICAL_REJECTED','files':[x.name for x in p.iterdir()]});continue
  summary=json.loads((p/'summary.json').read_text());rows=json.loads((p/'rows.json').read_text());modes={}
  for mode in ('eager','graph'):
   rr=[r for r in rows if r['mode']==mode];modes[mode]={'request_seconds_mean':statistics.mean(r['request_seconds'] for r in rr),'request_seconds_sd':statistics.stdev(r['request_seconds'] for r in rr),'tpot_seconds_mean':statistics.mean(r['tpot_seconds'] for r in rr),'ttft_seconds_mean':statistics.mean(r['ttft_seconds'] for r in rr),'tokens_per_second':summary['batch']/statistics.mean(r['tpot_seconds'] for r in rr),'peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in rr),'reserved_bytes':max(r['reserved_bytes'] for r in rr),'raw':rr}
  bench.append({'directory':str(p.relative_to(ROOT)),'summary':summary,'modes':modes})
 comparisons=[]
 for batch in (1,16,32):
  full=[x for x in bench if x['summary']['batch']==batch and x['summary']['engine'] in ('native','state-full')];compressed=[x for x in bench if x['summary']['batch']==batch and x['summary']['engine'] not in ('native','state-full')]
  if len(full)==2 and compressed:
   best=min(full,key=lambda x:x['modes']['graph']['request_seconds_mean']);candidate=compressed[0];aa=[r['request_seconds'] for r in best['modes']['graph']['raw']];bb=[r['request_seconds'] for r in candidate['modes']['graph']['raw']];ratio=bootstrap_ratio(aa,bb);comparisons.append({'batch':batch,'strongest_full':best['summary']['engine'],'candidate':candidate['summary']['engine'],**ratio,'cache_bytes_saved':best['summary']['cache_bytes']-candidate['summary']['cache_bytes'],'peak_allocated_bytes_saved':best['modes']['graph']['peak_allocated_bytes']-candidate['modes']['graph']['peak_allocated_bytes'],'provisional_time_gate':ratio['mean_request_improvement']>=.05 and ratio['ci95'][0]>0})
 resource={'exclusive_worker_wall_seconds':wall,'worker_attempts':len(exits),'nonzero_exits':sum(r['returncode']!=0 for r in exits),'contention_exits':sum(r.get('contention',False) for r in exits),'budget_timeouts':sum(r.get('budget_timeout',False) for r in exits),'recorded_guard_wait_seconds':sum(r.get('wait_seconds',0) for r in starts),'sampled_peak_mib':max([r.get('sampled_peak_mib',0) for r in exits]+[r['memory_used_mib'] for r in telemetry]+[0]),'telemetry_samples':len(telemetry),'telemetry_scope':'H new queue sampling only, partial early legacy queues have no telemetry; not whole-stage GPU active time/energy.'};raw=[p for p in base.rglob('*') if p.is_file()];result={'resources':resource,'benchmark_cells':bench,'failed_benchmark_cells':failed,'comparisons':comparisons,'raw_bytes_at_collection':sum(p.stat().st_size for p in raw),'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'numpy_version':np.__version__,'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};out=ROOT/args.output;assert not out.exists(),'Use a new audit filename';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'resources':resource,'comparisons':comparisons},indent=2))
if __name__=='__main__':main()
