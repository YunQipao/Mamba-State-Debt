"""Whitelist-based AST derivation audit of the opt-in native forward patch."""
import argparse,ast,copy,difflib,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--official-dir',required=True);p.add_argument('--output',default='results/public/review/precision_source_review.json');a=p.parse_args();official=Path(a.official_dir).resolve();manifest=json.loads((ROOT/'docs/precision_source_manifest.json').read_text());derived=ROOT/manifest['derived'];text=derived.read_text();tree=ast.parse(text);names=['_chunk_cumsum_fwd_kernel','_chunk_state_fwd_kernel','_chunk_cumsum_fwd','_chunk_state_fwd','_chunk_scan_fwd_kernel','_chunk_scan_fwd'];actual={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))};original={};source_hashes={}
for item in manifest['sources']:
 file=official/Path(item['path']).name;source_hashes[item['path']]=hashlib.sha256(file.read_bytes()).hexdigest();assert source_hashes[item['path']]==item['sha256'];source=file.read_text()
 for node in ast.parse(source).body:
  if isinstance(node,ast.FunctionDef) and node.name in names:original[node.name]=(node,source)
assert set(actual)==set(names+['_exp_fp32']) and set(original)==set(names)
changes=[]
class Approved(ast.NodeTransformer):
 def __init__(self,fn):self.fn=fn
 def visit_Assign(self,node):
  node=self.generic_visit(node)
  if self.fn=='_chunk_cumsum_fwd_kernel' and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='dA':
   assert isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Mult);node.value=ast.Call(func=ast.Attribute(value=node.value,attr='to',ctx=ast.Load()),args=[ast.Attribute(value=ast.Name(id='tl',ctx=ast.Load()),attr='float64',ctx=ast.Load())],keywords=[]);changes.append({'function':self.fn,'rule':'cast FP32 dt*A result to FP64 before cumulative sum'})
  return node
 def visit_Call(self,node):
  node=self.generic_visit(node)
  if self.fn=='_chunk_cumsum_fwd' and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr=='empty':
   # Only the dA buffer allocation; the dt output must remain FP32.
   for keyword in node.keywords:
    if keyword.arg=='dtype' and ast.unparse(keyword.value)=='torch.float32' and any(isinstance(parent,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='dA_cumsum' for t in parent.targets) and parent.value is node for parent in ast.walk(self.root)):
     keyword.value=ast.parse('torch.float64',mode='eval').body;changes.append({'function':self.fn,'rule':'dA_cumsum output buffer FP64 only'})
  if self.fn in ['_chunk_state_fwd_kernel','_chunk_scan_fwd_kernel']:
   if isinstance(node.func,ast.Attribute) and node.func.attr=='to' and ast.unparse(node.args[0])=='tl.float32' and isinstance(node.func.value,ast.Call) and ast.unparse(node.func.value.func)=='tl.load' and 'dA_cumsum_ptr' in ast.unparse(node.func.value.args[0]):
    node.args[0]=ast.parse('tl.float64',mode='eval').body;changes.append({'function':self.fn,'rule':'load cumulative decay in FP64 for subtraction'})
   if ast.unparse(node.func)=='tl.exp':node.func=ast.Name(id='_exp_fp32',ctx=ast.Load());changes.append({'function':self.fn,'rule':'cast exponential input to FP32 after FP64 subtraction'})
  return node
checks=[];baseline=[]
for name in names:
 node,source=original[name];expected=copy.deepcopy(node);transform=Approved(name);transform.root=expected;expected=ast.fix_missing_locations(transform.visit(expected));equal=ast.dump(expected,include_attributes=False)==ast.dump(actual[name],include_attributes=False);checks.append({'function':name,'only_approved_ast_changes':equal});first=min([node.lineno]+[d.lineno for d in node.decorator_list]);baseline.append('\n'.join(source.splitlines()[first-1:node.end_lineno]))
helper=ast.parse('@triton.jit\ndef _exp_fp32(x):\n    return tl.exp(x.to(tl.float32))').body[0];assert ast.dump(helper,include_attributes=False)==ast.dump(actual['_exp_fp32'],include_attributes=False)
imports=[ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))];expected_imports=['import math','import torch','import triton','import triton.language as tl','from packaging import version','from mamba_ssm.ops.triton.softplus import softplus','from mamba_ssm.utils.determinism import autotune_configs'];assert imports==expected_imports
assignments=[n for n in tree.body if isinstance(n,ast.Assign)];assert len(tree.body)==15 and len(assignments)==1
assert ast.dump(assignments[0],include_attributes=False)==ast.dump(ast.parse("TRITON_22=version.parse(triton.__version__) >= version.parse('2.2.0')").body[0],include_attributes=False)
assert hashlib.sha256(derived.read_bytes()).hexdigest()==manifest['derived_sha256']
assert all(c['only_approved_ast_changes'] for c in checks),checks
header='''# Generated official forward-function extract for derivation review, not an upstream file.\n# Imports normalized; six functions retain upstream code and decorators.\nimport math\nimport torch\nimport triton\nimport triton.language as tl\nfrom packaging import version\nfrom mamba_ssm.ops.triton.softplus import softplus\nfrom mamba_ssm.utils.determinism import autotune_configs\nTRITON_22=version.parse(triton.__version__) >= version.parse('2.2.0')\n\n'''
patch=''.join(difflib.unified_diff((header+'\n\n'.join(baseline)+'\n').splitlines(True),text.splitlines(True),fromfile='generated-official-forward-extract',tofile='src/ssd_precision_cuda.py'))
(ROOT/'docs/scan_precision_complete_derivation.patch').write_text(patch)
report={'status':'PASS','upstream_commit':manifest['sources'][0]['commit'],'source_sha256':source_hashes,'derived_sha256':manifest['derived_sha256'],'functions':checks,'approved_changes':changes,'helper_and_imports_verified':True,'actual_git_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'AST equality after explicit minimal rewrites, complete generated-extract diff including helper/imports; not proof of arbitrary backward/packed/dtype paths. dt*A multiplication remains FP32; only its accumulation/subtraction is FP64.'}
out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'functions':len(checks),'approved_transform_sites':len(changes)}))
