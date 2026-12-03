"""Attribute recorded source hashes without inventing an original Git HEAD."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args])
commits=git('log','--format=%H %ct').decode().splitlines();snapshots=[];blobs=set()
for line in commits:
 commit,stamp=line.split();files={}
 for row in git('ls-tree','-r',commit,'src','tests').decode().splitlines():
  left,path=row.split('\t');blob=left.split()[2]
  if path.endswith('.py') and not Path(path).name.startswith('._'):files[path]=blob;blobs.add(blob)
 snapshots.append({'commit':commit,'timestamp':int(stamp),'files':files})
bloblist=sorted(blobs);data=subprocess.run(['git','-C',str(ROOT),'cat-file','--batch'],input=('\n'.join(bloblist)+'\n').encode(),capture_output=True,check=True).stdout;pos=0;hashes={}
for blob in bloblist:
 end=data.index(b'\n',pos);header=data[pos:end].decode().split();size=int(header[2]);pos=end+1;hashes[blob]=hashlib.sha256(data[pos:pos+size]).hexdigest();pos+=size+1
for snap in snapshots:snap['hashes']={p:hashes[b] for p,b in snap.pop('files').items()}
records=[]
for path in sorted((ROOT/'results/private').rglob('*.json')):
 try:d=json.loads(path.read_text())
 except Exception:continue
 if not isinstance(d,dict):continue
 record=d if 'source_sha256' in d else d.get('provenance')
 if not isinstance(record,dict) or 'source_sha256' not in record:continue
 observed={p:v for p,v in record['source_sha256'].items() if not Path(p).name.startswith('._')};ignored=[p for p in record['source_sha256'] if Path(p).name.startswith('._')]
 compatible=[s['commit'] for s in snapshots if s['hashes']==observed and s['timestamp']<=record.get('unix_time',float('inf'))]
 config_ok=hashlib.sha256(json.dumps(record['config'],sort_keys=True).encode()).hexdigest()==record['config_sha256']
 records.append({'original_record':str(path.relative_to(ROOT)),'original_git_commit':record.get('git_commit'),'original_git_dirty':record.get('git_dirty'),'original_git_fields_valid':bool(record.get('git_commit')),'canonical_reproduction_commit':compatible[0] if compatible else None,'compatible_source_commits':compatible,'source_files_verified':len(observed),'ignored_nonexecuted_appledouble_files':ignored,'config_hash_valid':config_ok,'attribution_status':'EXACT_SOURCE_MATCH' if compatible else 'NO_EXACT_COMMITTED_SOURCE_SNAPSHOT','limitation':'Canonical commit is selected by matching all recorded executable source/test file hashes and commit time. It does not establish original HEAD or dirty state; scripts/config files outside recorded hashes require separate review.'})
summary={'scope':'Independent addendum; original provenance records intentionally unchanged. Git stderr/return code was previously ignored after tar restored macOS UID; empty commit and dirty=False were invalid. Project ownership fixed and future provenance now fails closed.','records':records,'exact_source_matches':sum(bool(r['compatible_source_commits']) for r in records),'total_records':len(records),'config_hashes_all_valid':all(r['config_hash_valid'] for r in records)}
p=ROOT/'results/public/provenance_addendum.json';p.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='records'}));print('unmatched:',[r['original_record'] for r in records if not r['compatible_source_commits']])
