"""Export source row indices and synthetic key banks, never natural text or outcomes."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 data=ROOT/'results/phase3g/data-v2';out={'schema':1,'scope':'Public source selection metadata and synthetic identities only; no natural text, tokens, predictions or private previous-stage inputs. Original provenance/seals remain private.','language':{},'memory_keys':{},'lambada':{},'expected_file_sha256':{}}
 for p in sorted(data.glob('*.jsonl')):
  rr=[json.loads(s) for s in p.read_text().splitlines()];out['expected_file_sha256'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
  if p.name.startswith('language-'):out['language'][p.stem[9:]]=[{**{k:r[k] for k in ('id','task','document_sha256','title','input_sha256')},'token_length':len(r['tokens'])} for r in rr]
  elif p.name.startswith('memory-'):
   banks={r['family_id']:r['key_strings'] for r in rr};out['memory_keys'][p.stem[7:]]=[banks[f'phase3g/{p.stem[7:]}/{i}'] for i in range(len(banks))]
  else:out['lambada'][p.stem[8:]]=[int(r['id'].rsplit('/',1)[1]) for r in rr]
 p=ROOT/'results/phase3g/probe-data-v1/lambada.jsonl';out['spar_probe_indices']=[int(json.loads(s)['id'].rsplit('/',1)[1]) for s in p.read_text().splitlines()];out['spar_probe_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();out['source_parquet_sha256']=json.loads((data/'summary.json').read_text())['source_sha256'];out['source_lambada_arrow_sha256']=json.loads((ROOT/'results/phase3g/probe-data-v1/summary.json').read_text())['source_arrow_sha256'];dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'research/phase3g/data-selection-index.json';assert not dest.exists();dest.write_text(json.dumps(out,indent=2)+'\n');print('Public selection index:',dest.stat().st_size,'bytes; no test outcomes')
if __name__=='__main__':main()
