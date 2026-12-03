"""Create sanitized public evidence without weights, text corpora or host IDs."""
import argparse,json,csv,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
p=argparse.ArgumentParser(); p.add_argument('--output',default='results/public/runs'); p.add_argument('--redact-root',action='append',default=[]); a=p.parse_args(); target=ROOT/a.output; target.mkdir(parents=True,exist_ok=True)
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,str):
        for root in [str(ROOT),*a.redact_root]:x=x.replace(root,'[PROJECT]')
        return x
    return x
inventory=[]
for directory in sorted((ROOT/'results/private').iterdir()):
    if not directory.is_dir():continue
    dest=target/directory.name; picked=[]
    for src in directory.glob('*'):
        if src.suffix not in ['.json','.jsonl']:continue
        dest.mkdir(parents=True,exist_ok=True)
        try:
            if src.suffix=='.json':write_json(dest/src.name,clean(json.loads(src.read_text())))
            else:(dest/src.name).write_text(''.join(json.dumps(clean(json.loads(s)),ensure_ascii=False)+'\n' for s in src.read_text().splitlines()))
            picked.append(src.name)
        except Exception as exc:print('retained private only',src.name,str(exc))
    if picked:inventory.append({'run':directory.name,'files':picked})
for name in ['data-check.json','data-check-final.json','data-check-frozen.json','formal-validation.json','provenance-check.json','asset-verification.json','full-competence-130.json','full-competence-370.json']:
    src=ROOT/'results/private'/name
    if src.exists():write_json(target/name,clean(json.loads(src.read_text())))
revisions=ROOT/'results/private/model_revisions.jsonl'
if revisions.exists():write_json(ROOT/'results/public/model_revisions.json',[json.loads(s) for s in revisions.read_text().splitlines()])
write_json(target/'inventory.json',inventory)
for directory in target.glob('benchmark-*'):
    src=directory/'raw.jsonl'
    if not src.exists():continue
    rows=[json.loads(s) for s in src.read_text().splitlines()]; keys=sorted(set().union(*(r.keys() for r in rows)))
    with (directory/'raw.csv').open('w') as f:
        w=csv.DictWriter(f,keys,lineterminator="\n"); w.writeheader(); w.writerows(rows)
print('exported',len(inventory),'runs')

telemetry=ROOT/'results/private/gpu_telemetry.jsonl'
if telemetry.exists():shutil.copy2(telemetry,ROOT/'results/public/gpu_telemetry.jsonl')
