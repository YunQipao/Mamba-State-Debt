"""Fetch only pinned public source files. Never overwrite an unverified asset."""
import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 lock=json.loads((Path(__file__).with_name('official-source-lock.json')).read_text())
 dest=ROOT/'assets/phase3g/sources/GHOST'
 for name,m in lock['files'].items():
  path=dest/name
  if path.exists():data=path.read_bytes()
  else:
   request=urllib.request.Request(lock['repository'].replace('https://github.com/','https://raw.githubusercontent.com/')+'/'+lock['commit']+'/'+name,headers={'User-Agent':'State-Debt-source-audit'})
   data=urllib.request.urlopen(request,timeout=60).read()
  assert len(data)==m['bytes'] and hashlib.sha256(data).hexdigest()==m['sha256'],name
  if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
 legacy=json.loads(json.dumps(lock));legacy.pop('previous_manifest_sha256');legacy['files'].pop('src/compressor/ghost2.py');blob=(json.dumps(legacy,indent=2)+'\n').encode();assert hashlib.sha256(blob).hexdigest()==lock['previous_manifest_sha256']
 for name,data in [('download-manifest.json',blob),('download-manifest-v2.json',(json.dumps(lock,indent=2)+'\n').encode())]:
  path=dest/name
  if path.exists():assert path.read_bytes()==data,name
  else:path.write_bytes(data)
 print('Pinned source files, license and both original manifests verified; no dependencies installed.')
if __name__=='__main__':main()
