"""CPU-only regression: actual checkpoint metadata/maps and wrong-model rejection."""
import ast,copy,hashlib,json,subprocess,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_static import load_candidate
from phase3b0_run import CAL
cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());order=json.loads((ROOT/CAL[cfg['model']]).read_text())['orders'];cases=[]
for run in ('w50-lm','w50-kd','w50-ssm','w67-kd','w83-kd','full-lm'):
 path=ROOT/'results/phase3d'/run;record=json.loads((path/'provenance.json').read_text());ck=torch.load(path/'best.pt',map_location='cpu',weights_only=False)
 for key in ('model','rank','lora_alpha'):assert cfg[key]==record['config'][key]
 selection={i:sorted(o[:round(24*ck['width'])]) for i,o in enumerate(order)};assert selection==ck['selection']
 for key,value in [('model','mamba2-370m'),('rank',16),('lora_alpha',32)]:
  bad=copy.deepcopy(cfg);bad[key]=value
  try:load_candidate(None,None,'results/phase3d/'+run,bad)
  except AssertionError:cases.append({'run':run,'wrong_field':key,'rejected_before_model_creation':True})
  else:raise AssertionError('Wrong checkpoint configuration accepted')
files=[]
for path in (ROOT/'research/phase3d').glob('*.py'):
 tree=ast.parse(path.read_text())
 for node in ast.walk(tree):
  if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='load_model':
   assert len(node.args)==1 and ast.unparse(node.args[0])=="cfg['model']",str(path)
   files.append(str(path.relative_to(ROOT)))
out={'status':'PASS','source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'checkpoint_maps_checked':6,'negative_cases':cases,'model_routing_files':sorted(set(files)),
 'scope':'CPU metadata/actual saved Head maps and pre-allocation rejection only. No new numerical, 370M, CUDA or device acceptance.'}
(ROOT/'results/phase3d/config-routing-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
