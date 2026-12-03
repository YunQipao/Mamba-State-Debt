"""Review tracked files and reachable Git blobs before public push (never pushes)."""
import argparse,gzip,hashlib,json,re,subprocess
from pathlib import Path
from review_audit_metadata import execution_metadata
ROOT=Path(__file__).resolve().parents[1]
def git(*args,**kw):return subprocess.check_output(['git','-C',str(ROOT),*args],**kw)
parser=argparse.ArgumentParser();parser.add_argument('--private-literal',action='append',default=[]);parser.add_argument('--output',default='results/public/public_safety_audit.json');args=parser.parse_args()
patterns={'private_key':r'BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY|/Users/[^\s`]+/\.ssh','access_token':r'(?<![A-Za-z0-9])(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,})','private_network':r'(?<![0-9.])(?:10(?:[.]\d{1,3}){3}|192[.]168(?:[.]\d{1,3}){2}|172[.](?:1[6-9]|2\d|3[01])(?:[.]\d{1,3}){2})(?![0-9.])'}
for i,value in enumerate(args.private_literal):patterns['private_literal_'+str(i)]=r'(?<![0-9A-Za-z])'+re.escape(value)+r'(?![0-9A-Za-z])'
files=git('ls-files','-z').decode().split('\0');files=[p for p in files if p];issues=[]
def scan(data,label):
 if label.endswith('.gz') and data.startswith(b'\x1f\x8b'):
  try:data=gzip.decompress(data)
  except (OSError,EOFError):issues.append({'location':label,'kind':'invalid_gzip'});return
 s=data.decode(errors='ignore')
 for kind,pattern in patterns.items():
  if re.search(pattern,s):issues.append({'location':label,'kind':kind})
for name in files:
 p=ROOT/name
 if p.stat().st_size>10*2**20:issues.append({'location':name,'kind':'large_file'})
 if name.startswith(('assets/','results/private/','.ssh/')) or p.suffix in ['.pt','.pth','.bin','.safetensors','.key','.pem']:issues.append({'location':name,'kind':'forbidden_asset_or_private_file'})
 scan(p.read_bytes(),name)
objects=git('rev-list','--objects','--all').decode().splitlines();ids=[];labels={}
for row in objects:
 oid,_,label=row.partition(' ');ids.append(oid);labels[oid]=label
if ids:
 data=subprocess.run(['git','-C',str(ROOT),'cat-file','--batch'],input=('\n'.join(ids)+'\n').encode(),capture_output=True,check=True).stdout;pos=0
 for oid in ids:
  end=data.index(b'\n',pos);header=data[pos:end].decode().split();size=int(header[2]);pos=end+1;blob=data[pos:pos+size];pos+=size+1
  if header[1]=='blob':scan(blob,labels[oid] or oid)
ignored=['assets/models/test.safetensors','results/private/test.json','.ssh/id_rsa','.env','.venv/bin/python']
actual=set(subprocess.check_output(['git','-C',str(ROOT),'check-ignore','--stdin'],input=('\n'.join(ignored)+'\n').encode()).decode().splitlines())
if actual!=set(ignored):issues.append({'kind':'gitignore_gap','paths':sorted(set(ignored)-actual)})
remote=git('remote','get-url','origin').decode().strip()
if remote!='https://github.com/YunQipao/Mamba-State-Debt.git':issues.append({'kind':'unexpected_origin'})
report={'audit_execution':execution_metadata(__file__),'status':'PASS' if not issues else 'FAIL','private_literal_rules':len(args.private_literal),'tracked_files_scanned':len(files),'reachable_objects_scanned':len(ids),'issues':issues,'gitignore_checks':'PASS' if actual==set(ignored) else 'FAIL','scope':'Known host/key/token patterns, tracked asset exclusion, file-size check, reachable Git history, including decompressed gzip metric records. Not proof against every possible secret. No public push performed.'}
p=ROOT/args.output;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));raise SystemExit(0 if not issues else 1)
