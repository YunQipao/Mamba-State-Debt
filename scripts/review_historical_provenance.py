"""Audit historical attribution without upgrading it to runtime attestation."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args])
old=json.loads((ROOT/'results/public/provenance_addendum.json').read_text());records=[];evidence={}
for r in old['records']:
 path=ROOT/r['original_record'];doc=json.loads(path.read_text());meta=doc if 'source_sha256' in doc else doc['provenance'];evidence[r['original_record']]=sha(path)
 cfg_valid=hashlib.sha256(json.dumps(meta['config'],sort_keys=True).encode()).hexdigest()==meta['config_sha256'];commit=r['canonical_reproduction_commit'];files={p:h for p,h in meta['source_sha256'].items() if not Path(p).name.startswith('._')};source_valid=bool(commit) and all(hashlib.sha256(git('show',commit+':'+p)).hexdigest()==h for p,h in files.items())
 original=meta.get('git_commit','');model_run='full-competence' in str(path) or ('mode' not in meta.get('config',{}) and 'provenance-check' not in str(path))
 records.append({'record':r['original_record'],'record_sha256':sha(path),'config_hash_valid':cfg_valid,'canonical_source_commit':commit,'source_files_verified':len(files),'all_recorded_source_files_match':source_valid,'runtime_git_attested':bool(original),'reported_original_git_commit':original,'historical_record_class':'ATTRIBUTABLE_WITH_LIMITS' if model_run else 'METADATA_OR_ATTRIBUTION_ONLY','unattested':['original HEAD and dirty state'] if not original else [],'persistent_limitations':['scripts/config files were not all hashed by schema1','executing Triton version was not recorded correctly per run (pytorch-triton distribution differs from imported triton)','weight/tokenizer hash manifests exist but were not cryptographically bound to every runtime load','source attribution does not prove actual execution of every file or original environment']})
# Independently check complete paired cohorts and every persisted consumed-token fingerprint.
cohort={};data=ROOT/'assets/data';actual={}
for split in ['test','lambada']:
 rs=[json.loads(x) for x in (data/(split+'.jsonl')).read_text().splitlines()]
 for r in rs:
  payload=r['tokens'] if 'tokens' in r else [r['context'],r['target']];h=hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest();assert h==r['token_sha256'];actual[r['id']]=h
for size in ['130','370']:
 p=ROOT/f'results/private/benchmark-{size}-final/raw.jsonl';rs=[json.loads(x) for x in p.read_text().splitlines()];keys=[(r['strategy'],r['mask_seed'],r['task'],r['id']) for r in rs];ok=len(keys)==len(set(keys))==1295 and all(r['input_sha256']==actual[r['id']] for r in rs);cohort[size]={'rows':len(rs),'consumed_token_identity_verified':ok};assert ok;evidence[str(p.relative_to(ROOT))]=sha(p)
for size in ['130','370']:
 p=ROOT/f'results/private/matmamba-{size}-final/raw.jsonl';rs=[json.loads(x) for x in p.read_text().splitlines()];cohort['MatMamba-'+size]={'rows':len(rs),'lambada_per_row_consumed_token_hash':'NOT_RECORDED; source-level conversion only, not runtime-token attestation'};evidence[str(p.relative_to(ROOT))]=sha(p)
assert all(r['config_hash_valid'] and r['all_recorded_source_files_match'] for r in records)
report={'audit_status':'PASS_AS_ATTRIBUTION_AUDIT','historical_runtime_status':'INCOMPLETE_NOT_REPAIRED','original_runtime_git_missing':sum(not r['runtime_git_attested'] for r in records),'attributed_records':len(records),'records':records,'cohorts':cohort,'decision':'Historical primary numbers remain source-attributable evidence with explicit provenance limits. No blank HEAD is backfilled. New review runs require schema2 actual HEAD, clean critical files, executing-module hashes, all consumed artifacts and result seals.','evidence_hashes':evidence}
out=ROOT/'results/public/review';out.mkdir(parents=True,exist_ok=True);(out/'historical_provenance_review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['records','evidence_hashes','cohorts']}))
