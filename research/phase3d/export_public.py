"""Export exact selected metrics; never export inputs, checkpoints or machine logs."""
import argparse,gzip,hashlib,json
from pathlib import Path
def sha(data):return hashlib.sha256(data).hexdigest()
def no_tokens(obj):
 if isinstance(obj,dict):
  for k,v in obj.items():
   assert not (k in ('tokens','gpt2_tokens','null_tokens','target','generated') and isinstance(v,list)),k
   no_tokens(v)
 elif isinstance(obj,list):
  for v in obj:no_tokens(v)
def main():
 p=argparse.ArgumentParser();p.add_argument('--private-root',type=Path,required=True);a=p.parse_args()
 source=a.private_root.resolve();root=Path(__file__).resolve().parents[2];out=root/'docs/phase3d';out.mkdir(parents=True,exist_ok=True)
 records=[];raw=source/'results/phase3d'
 allowed={'summary.json','provenance.json','seal.json','rows.json','cases.json','lora-vjp.json','gradients.json','architecture.json',
 'curve.json','steps.jsonl','baseline-validation.json','best-validation.json','full-validation.json'}
 for directory in sorted(raw.iterdir()):
  if not directory.is_dir() or not (directory/'provenance.json').exists():continue
  prov=json.loads((directory/'provenance.json').read_text());sealed=(directory/'seal.json').exists();original=json.loads((directory/'seal.json').read_text()) if sealed else None
  for path in sorted(directory.iterdir()):
   if not path.is_file() or (path.name not in allowed and not path.name.startswith('gradient-')):continue
   if directory.name=='matmamba-recall-v1' and path.name=='rows.json':continue # Contains generated/target Token IDs.
   data=path.read_bytes()
   if path.suffix=='.json':no_tokens(json.loads(data))
   elif path.suffix=='.jsonl':
    for line in data.splitlines():no_tokens(json.loads(line))
   if sealed and path.name!='seal.json':assert original['files'][path.name]['sha256']==sha(data)
   target=out/'evidence'/directory.name/(path.name+'.gz');target.parent.mkdir(parents=True,exist_ok=True);packed=gzip.compress(data,mtime=0);target.write_bytes(packed)
   records.append({'path':str(target.relative_to(root)),'private_path':str(path.relative_to(source)),'original_sha256':sha(data),'gzip_sha256':sha(packed),
    'original_bytes':len(data),'private_source_commit':prov['git_commit'],'original_completion_seal_present':sealed})
 for name in ('verification.json','config-routing-audit.json'):
  data=(raw/name).read_bytes();no_tokens(json.loads(data));target=out/'evidence'/(name+'.gz');target.parent.mkdir(parents=True,exist_ok=True);packed=gzip.compress(data,mtime=0);target.write_bytes(packed)
  records.append({'path':str(target.relative_to(root)),'private_path':'results/phase3d/'+name,'original_sha256':sha(data),'gzip_sha256':sha(packed),'original_bytes':len(data),'kind':'closing_CPU_audit_not_original_experiment_seal'})
 manifest={'schema':1,'exporter_sha256':sha(Path(__file__).read_bytes()),'private_final':'3627bf267588628317f29292d1fd7580f581eb0a','files':records,
 'scope':'Exact deterministic gzip of selected metrics/provenance/original seals and failed partials. Subset only: no token datasets, target/generated token records, model/adapter/optimizer checkpoints, telemetry, machine logs, private LOG or sync receipt. Original seals list omitted files; this is not a full private archive or public-only CUDA verification.'}
 (out/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Exported exact evidence files:',len(records))
if __name__=='__main__':main()
