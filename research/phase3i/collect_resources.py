"""All I worker attempts, wait telemetry and stored evidence, without fabricated GPU active hours."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();base=ROOT/'results/phase3i';events={};telemetry=[]
 for f in base.rglob('events.jsonl'):
  for line in f.read_text().splitlines():
   r=json.loads(line);events[r['event'],r.get('unix_time'),r.get('output')]=r
 for f in base.glob('queue-*/telemetry.jsonl'):telemetry.extend(json.loads(line) for line in f.read_text().splitlines())
 exits=[r for r in events.values() if r['event']=='exit'];starts=[r for r in events.values() if r['event']=='start'];wall=sum(r['seconds'] for r in exits);assert wall<=21600
 result={'exclusive_worker_wall_seconds':wall,'attempts':len(exits),'failed_attempts':sum(r['returncode']!=0 for r in exits),'contention_exits':sum(r.get('contention',False) for r in exits),'wait_seconds':sum(r.get('wait_seconds',0) for r in starts),'sampled_peak_mib':max([r.get('sampled_peak_mib',0) for r in exits]+[0]),'telemetry_samples':len(telemetry),'workers':exits,'raw_bytes_at_collection':sum(f.stat().st_size for f in base.rglob('*') if f.is_file()),'source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Exclusive worker process wall includes loading/compilation/diagnostic Python/IO, not pure CUDA active time or energy. Wait is guard wait incl5s idle safety. NVML sample peak includes diagnostic copies, not deployment benchmark. CPU preparation/audits excluded.'};out=ROOT/a.output;assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='workers'},indent=2))
if __name__=='__main__':main()
