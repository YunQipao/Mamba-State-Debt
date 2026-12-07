"""Exercise actual case/Path parser without requiring CUDA packages on the Mac."""
import ast,json,tempfile,types
from pathlib import Path
import numpy as np
class Array(np.ndarray):
 def to(self,*args):return self
q=np.eye(128).view(Array)
class Tier:
 def share_q(self,v):return types.SimpleNamespace(q=v)
p=Path(__file__).resolve().parents[1]/'research/phase3g/dynamic.py';fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='plans')
with tempfile.TemporaryDirectory() as td:
 root=Path(td);path=root/'results/phase3g/ghost2-calibration-v1/mappings.json';path.parent.mkdir(parents=True);path.write_text(json.dumps({'96':{'coordinates':[list(range(96)) for _ in range(24)]}}));scope={'ROOT':root,'json':json,'torch':types.SimpleNamespace(eye=lambda *a,**kw:q),'make_tiers':lambda *a,**kw:kw['heads'],'head_selection':lambda key,count:(key,count)};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),scope);full=[Tier() for _ in range(24)];bases={'q': [q]*24,'q_dt':[q]*24}
 for name,rank in [('bass96-all',96),('bass112-all',112),('bass64-all',64),('coordinate96-all',96)]:
  tiers,other=scope['plans'](None,full,bases,name);assert len(tiers)==24 and all(t.q.shape==(128,rank) for t in tiers) and all(c.shape==(128,128-rank) for c in other)
 tiers,other=scope['plans'](None,full,bases,'bass96-layer12');assert sum(t.q is not None for t in tiers)==1 and tiers[12].q.shape==(128,96)
 assert scope['plans'](None,full,bases,'head-joint18')[0]==('joint',18)
print('6 actual plan/Path interface cases PASS; no replacement for CUDA acceptance')

# Metadata must not silently relabel the fixed accepted130M FP32 runtime.
import json,copy
cp=Path(__file__).resolve().parents[1]/"research/phase3g/common.py"
node=next(n for n in ast.parse(cp.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="frozen_config")
ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(cp),"exec"),ns)
cfg=json.loads(cp.with_name("config.json").read_text());assert ns["frozen_config"](cfg)==cfg
for key,value in [("model","mamba2-370m"),("precision","bfloat16"),("device","cpu"),("confirmation_documents",32)]:
 bad=copy.deepcopy(cfg);bad[key]=value
 try:ns["frozen_config"](bad)
 except AssertionError:pass
 else:raise AssertionError("Metadata relabelling was accepted: "+key)
print("4 altered runtime/data metadata identities rejected; valid frozen configuration preserved")
