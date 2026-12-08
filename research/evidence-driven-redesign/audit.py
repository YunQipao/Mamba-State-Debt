"""Original source/input/seal integrity and all queue attempts, not scientific acceptance."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/private/evidence-driven-redesign'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gitbytes(g,p):return subprocess.check_output(['git','show',g+':'+p],cwd=ROOT,stderr=subprocess.DEVNULL)
def main():
 cache={};results=[]
 for p in sorted(BASE.rglob('provenance.json')):
  r=json.loads(p.read_text());head=r['git_commit'];assert r['critical_source_clean'];assert hashlib.sha256(json.dumps(r['config'],sort_keys=True).encode()).hexdigest()==r['config_sha256']
  for f,h in r['critical_file_sha256'].items():assert hashlib.sha256(gitbytes(head,f)).hexdigest()==h,f
  for f,m in r['artifact_sha256'].items():
   try:b=gitbytes(head,f);h=hashlib.sha256(b).hexdigest();n=len(b)
   except subprocess.CalledProcessError:
    if f not in cache:cache[f]=(sha(ROOT/f),(ROOT/f).stat().st_size)
    h,n=cache[f]
   assert (h,n)==(m['sha256'],m['bytes']),f
  if (p.parent/'seal.json').exists():
   for n,m in json.loads((p.parent/'seal.json').read_text())['files'].items():assert sha(p.parent/n)==m['sha256']
   state='SEALED_INTEGRITY_PASS'
  else:state='PARTIAL_PRESERVED'
  assert r['precision_profile']=='fp64_cumsum';results.append({'run':p.parent.name,'git':head,'status':state,'scientific_status':json.loads((p.parent/'summary.json').read_text()).get('status') if (p.parent/'summary.json').exists() else 'INCOMPLETE'})
 for folder,script in [('cpu-pilot-v1','cpu_pilot.py'),('branch-store-v1','branch_store_pilot.py')]:
  p=BASE/folder;r=json.loads((p/'results.json').read_text());head=r['source_git']
  for n,m in json.loads((p/'seal.json').read_text())['files'].items():assert sha(p/n)==m
  sources=r.get('sources',{script:r.get('source_sha256')})
  for f,h in sources.items():assert hashlib.sha256(gitbytes(head,'research/evidence-driven-redesign/'+f)).hexdigest()==h
  results.append({'run':folder,'git':head,'status':'CPU_SOURCE_AND_SEAL_PASS','scientific_status':'SYNTHETIC_ONLY'})
 events=[]
 for p in BASE.glob('queue-*/events.jsonl'):events.extend(json.loads(l) for l in p.read_text().splitlines())
 exits=[r for r in events if r['event']=='exit'];starts=[r for r in events if r['event']=='start'];wall=sum(r['seconds'] for r in exits);assert wall<=43200
 out=BASE/'audit-v1.json';assert not out.exists();out.write_text(json.dumps({'status':'PASS','runs':results,'gpu_worker_wall_seconds':wall,'guard_wait_seconds':sum(r['wait_seconds'] for r in starts),'worker_count':len(exits),'nonzero_exits':sum(r['returncode']!=0 for r in exits),'sampled_peak_mib':max([r.get('sampled_peak_mib',0) for r in exits]+[0]),'source_git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':sha(Path(__file__)),'scope':'No source/number rewrite; Native rejects and approximate INT8 unqualified status remain. Worker wall includes loading/compilation, not CUDA-active time.'},indent=2)+'\n');print(out.read_text())
if __name__=='__main__':main()
