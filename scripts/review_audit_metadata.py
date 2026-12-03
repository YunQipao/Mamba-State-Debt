"""Source receipt for new CPU audit executions; never repairs primary run records."""
import hashlib,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def execution_metadata(script,**extra):
 head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip();files={}
 for path in [Path(script).resolve(),Path(__file__).resolve()]:
  relative=str(path.relative_to(ROOT));digest=hashlib.sha256(path.read_bytes()).hexdigest();expected=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',head+':'+relative])).hexdigest()
  if digest!=expected:raise RuntimeError('Uncommitted audit source '+relative)
  files[relative]=digest
 return {'git_commit':head,'executed_audit_source_sha256':files,'python_version':sys.version,**extra,'scope':'This new CPU audit execution only; not retrospective primary-run attestation.'}
