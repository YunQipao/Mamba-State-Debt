"""CPU-only driver import checks; no numerical or CUDA claim."""
import runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent
namespace=runpy.run_path(str(HERE/'execution.py'),run_name='phase3h_execution_import_contract')
for symbol in ('assert_close','graph_gate','call','copied','compact_build','measure','NativeSession','StateSession','resident'):assert callable(namespace[symbol]),symbol
assert not namespace['torch'].cuda.is_initialized(),'Import-only contract allocated CUDA context'
print('9 performance import contracts PASS; CUDA context uninitialized')
