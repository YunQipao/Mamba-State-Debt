"""Download public, revision-locked assets; no credentials in source."""
import json,argparse,hashlib,urllib.request,tarfile
from pathlib import Path
from huggingface_hub import snapshot_download
from runtime import ROOT,write_json
p=argparse.ArgumentParser(); p.add_argument('--manifest',default='results/public/model_revisions.json'); p.add_argument('--matmamba-source',action='store_true'); p.add_argument('--verify-only',action='store_true'); a=p.parse_args()
if not a.verify_only:
    for row in json.loads((ROOT/a.manifest).read_text()):
        name=row['model']; pats=['config.json','pytorch_model.bin'] if 'mamba' in name.lower() else ['config.json','tokenizer*','special_tokens_map.json','merges.txt','vocab.json']
        local_name='gpt2' if name=='openai-community/gpt2' else name.split('/')[-1]
        snapshot_download(name,revision=row['revision'],local_dir=ROOT/'assets/models'/local_name,allow_patterns=pats,max_workers=2)
if a.matmamba_source and not a.verify_only and not (ROOT/'third_party/MatMamba').exists():
    sha='3233d4c7e7652ec13f203eb7b03f339c181660f6'; dest=ROOT/'third_party'; dest.mkdir(parents=True,exist_ok=True); archive=dest/'MatMamba.tar.gz'
    urllib.request.urlretrieve(f'https://codeload.github.com/GenRobo/MatMamba/tar.gz/{sha}',archive)
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            if not (dest/member.name).resolve().is_relative_to(dest.resolve()): raise ValueError('unsafe archive path')
            if member.issym() or member.islnk(): raise ValueError('archive links disallowed')
        tf.extractall(dest,filter='data')
    (dest/f'MatMamba-{sha}').rename(dest/'MatMamba')
expected=json.loads((ROOT/'results/public/model_files.json').read_text()); mismatches=[]
for row in expected:
    path=ROOT/row['path']
    if path.name=='README.md': continue
    h=hashlib.sha256()
    if not path.exists(): mismatches.append(row['path']+' MISSING'); continue
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    if h.hexdigest()!=row['sha256']: mismatches.append(row['path'])
for row in json.loads((ROOT/'docs/official_source_manifest.json').read_text()):
    path=ROOT/row['port_path'] if 'port_path' in row else ROOT/'third_party/MatMamba'/row['path']
    sha=row.get('port_sha256',row.get('sha256'))
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha: mismatches.append(str(path.relative_to(ROOT)))
precision=json.loads((ROOT/'docs/precision_source_manifest.json').read_text())
if hashlib.sha256((ROOT/precision['derived']).read_bytes()).hexdigest()!=precision['derived_sha256']: mismatches.append(precision['derived'])
write_json(ROOT/'results/private/asset-verification.json',{'status':'PASS' if not mismatches else 'FAIL','mismatches':mismatches})
if mismatches: raise SystemExit(1)
