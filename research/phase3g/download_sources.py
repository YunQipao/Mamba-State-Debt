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
 print('Pinned source files and license verified; no dependencies installed.')
if __name__=='__main__':main()
