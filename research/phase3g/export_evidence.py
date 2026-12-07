"""Whitelisted public evidence metadata; never copy private text, tensors or hosts."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'results/phase3g'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 audit=json.loads((RAW/'integrity-v4.json').read_text());assert audit['status'] in ('PASS','PASS_WITH_QUARANTINE');entries=[];environments={};models={}
 for r in audit['runs']:
  p=ROOT/r['directory']
  if not (p/'provenance.json').exists():
   entries.append({'directory':r['directory'],'source_git':None,'integrity_status':r['status'],'original_provenance_sha256':None,'original_completion_seal_sha256':None,'scope':'Initialization stopped before original provenance/model execution; forensic queue record only, no invented source identity.'});continue
  prov=json.loads((p/'provenance.json').read_text());env={k:prov.get(k) for k in ('distribution_versions','executing_modules','active_combined_forward_bindings','torch_loaded_version','triton_loaded_version','cuda_runtime','cuda_device','precision_profile','triton_f32_default','declared_precision_environment')};key=hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest();environments[key]=env
  for path,m in prov['artifact_sha256'].items():
   if path.startswith('assets/models/'):models[path]=m
  entries.append({'directory':r['directory'],'source_git':prov['git_commit'],'config_sha256':prov['config_sha256'],'environment_sha256':key,'original_provenance_sha256':sha(p/'provenance.json'),'original_completion_seal_sha256':sha(p/'seal.json') if (p/'seal.json').exists() else None,'integrity_status':r['status'],'scope':'Original identities retained; missing completion seal is not repaired.'})
 result={'status':audit['status'],'integrity_file':'results/phase3g/integrity-v4.json','original_failed_audit_sha256':sha(RAW/'integrity-v1.json'),'scope':'Whitelisted aggregate source/environment/model fingerprints only. Raw inputs, predictions, checkpoints, operational logs and host information stay private. Integrity proves source/file identity, not scientific correctness.','integrity_sha256':sha(RAW/'integrity-v4.json'),'analysis_sha256':sha(ROOT/'research/phase3g/analysis.json'),'runs':entries,'environments':environments,'model_file_fingerprints':models,'source_row_index_sha256':sha(ROOT/'research/phase3g/data-selection-index.json'),'source_lock_sha256':sha(ROOT/'research/phase3g/official-source-lock.json')};dest=ROOT/'research/phase3g/EVIDENCE_SUMMARY.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n');print('Public metadata exported:',len(entries),'original runs')
if __name__=='__main__':main()
