"""Iteration2: actual storage ownership, isolation and materialization, synthetic CPU only."""
from pathlib import Path
import hashlib,json,platform,subprocess,time
import numpy as np
from branch_store import Store
from cpu_pilot import check,timed
ROOT=Path(__file__).resolve().parents[2]
def main():
 rng=np.random.default_rng(12082027);out=ROOT/'results/private/evidence-driven-redesign/branch-store-v1';out.mkdir(exist_ok=False);rows=[]
 for length in (4,16,64,128):
  for forks in (4,16):
   root=rng.normal(0,.1,(24,64,128)).astype('float32');conv=rng.normal(size=(1792,4)).astype('float32');s=Store(root,conv);refs={};before_hash=hashlib.sha256(s.ancestor.tobytes()).hexdigest()
   for key in range(forks):
    x=rng.normal(0,.1,(length,24,64)).astype('float32');b=rng.normal(0,.1,(length,24,128)).astype('float32');a=rng.uniform(.97,.999,(length,24)).astype('float32');u=x.transpose(1,2,0).copy();v=b.transpose(1,0,2).copy();acc=np.ones(24,dtype='float32')
    for k in reversed(range(length)):u[:,:,k]*=acc[:,None];acc*=a[k]
    ref=root.astype('float64')
    for k in range(length):ref=a[k,:,None,None].astype('float64')*ref+x[k].astype('float64')[:,:,None]*b[k].astype('float64')[:,None,:]
    refs[key]=ref;s.add(key,acc,u,v,conv);assert check(s.restore(key),ref)['pass']
   assert hashlib.sha256(s.ancestor.tobytes()).hexdigest()==before_hash;before=s.bytes();t=time.perf_counter();s.adapt();transition=time.perf_counter()-t;after=s.bytes();guards=[check(s.restore(key),ref) for key,ref in refs.items()];assert all(g['pass'] for g in guards)
   restored=s.restore(0);restored[:]=999;assert check(s.restore(0),refs[0])['pass'];dense=forks*(root.nbytes+conv.nbytes)
   rows.append({'length':length,'forks':forks,'actual_before_bytes':before,'actual_after_bytes':after,'dense_no_ancestor_bytes':dense,'ancestor_released':s.ancestor is None,'materialization_transition_seconds':transition,'restore':timed(lambda:s.restore(0)),'checks':guards,'restore_copy_and_ancestor_isolation':'PASS','scope':'Real CPU NumPy backing storage; one local layer, synthetic branch-specific actual input streams. Transient reference arrays excluded from persistent store. No whole-model/GPU/Agent SLA claim.'})
 r={'source_git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('branch_store.py'),Path(__file__).with_name('cpu_pilot.py')]},'numpy':np.__version__,'platform':platform.platform(),'rows':rows,'gpu_worker_seconds':0};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');(out/'seal.json').write_text(json.dumps({'files':{'results.json':hashlib.sha256((out/'results.json').read_bytes()).hexdigest()}},indent=2)+'\n');print(json.dumps([{k:v for k,v in x.items() if k in ['length','forks','actual_before_bytes','actual_after_bytes','dense_no_ancestor_bytes']} for x in rows],indent=2))
if __name__=='__main__':main()
