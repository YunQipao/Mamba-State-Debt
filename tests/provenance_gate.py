"""Metadata-only regression: Git failures must not produce fake clean provenance."""
import argparse,types
import runtime
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();positive=runtime.provenance({'mode':'metadata_only','no_model_execution':True});assert len(positive['git_commit'])==40
original=runtime.subprocess.run
try:
 def broken(args,**kwargs):
  if args and args[0]=='git':return types.SimpleNamespace(returncode=128,stdout='',stderr='simulated Git refusal')
  return original(args,**kwargs)
 runtime.subprocess.run=broken
 try:runtime.provenance({'mode':'negative_metadata_check'})
 except RuntimeError as exc:assert 'Git provenance unavailable' in str(exc)
 else:raise AssertionError('Git error silently accepted')
finally:runtime.subprocess.run=original
runtime.write_json(a.output,{'status':'PASS','positive_git_read':'PASS','negative_git_refusal':'PASS','provenance':positive,'scope':'metadata only, no model test or quality rerun'})
print('provenance gate PASS')
