"""Read-only NVML CLI telemetry; no device mutation or process control."""
import json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'results/phase3f';root.mkdir(parents=True,exist_ok=True)
with (root/'telemetry.jsonl').open('x') as f:
 while not (root/'stop-telemetry').exists():
  try:
   v=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',');r={'unix_time':time.time(),'utilization_percent':float(v[0]),'memory_used_mib':float(v[1])}
  except Exception as e:r={'unix_time':time.time(),'error':repr(e)}
  f.write(json.dumps(r)+'\n');f.flush();time.sleep(1)
