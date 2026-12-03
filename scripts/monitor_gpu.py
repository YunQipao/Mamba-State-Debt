"""Read-only one-second GPU telemetry for this active experiment session."""
import argparse,csv,json,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--stop-file',required=True);p.add_argument('--gpu-index',default='0');p.add_argument('--seconds',type=int,default=10800);a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);started=time.time()
while time.time()-started<a.seconds and not Path(a.stop_file).exists():
 row={'unix_time':time.time()}
 q=subprocess.run(['nvidia-smi','-i',a.gpu_index,'--query-gpu=memory.used,memory.total,utilization.gpu,clocks.sm,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
 try:
  vals=next(csv.reader(q.stdout.splitlines()));row.update(dict(zip(['memory_used_mib','memory_total_mib','utilization_percent','sm_clock_mhz','temperature_c','power_w'],[float(x.strip()) for x in vals])))
  procs=subprocess.run(['nvidia-smi','-i',a.gpu_index,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True);row['gpu_process_count']=sum(x.strip().isdigit() for x in procs.stdout.splitlines());row['status']='ok'
 except Exception as exc:row.update(status='error',error=str(exc))
 with out.open('a') as f:f.write(json.dumps(row)+'\n')
 time.sleep(1)
