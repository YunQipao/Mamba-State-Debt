"""CPU-only capacity/restore-cost model driven by sealed pilot measurements.

No serving throughput claim. Immutable 640-token histories, serialized restores.
"""
import collections,hashlib,json,random
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
source=ROOT/'research-redesign/analysis.json'
pilot=json.loads(source.read_text())
rng=random.Random(734219)
population=list(range(256));weights=[1/(i+1)**1.1 for i in population]
trace=rng.choices(population,weights=weights,k=1024)
report={'scope':'Synthetic immutable 640-token sessions; no append, overlap, bandwidth contention or serving throughput modeled. State-only GPU quota 512MiB excludes model/workspace. Latencies inherited from a single old document. INT8 quality not independently accepted.',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'seed':734219,'sessions':256,'arrivals':1024,'gpu_state_quota_bytes':512*2**20,'cpu_quota_bytes':8*2**30,
        'trace_sha256':hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
        'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'models':{}}
for model,v in pilot['models'].items():
 s=v['storage'];full=s['state_bytes'];quota=report['gpu_state_quota_bytes'];hot=min(256,quota//full)
 methods={}
 specs=[('gpu_resident',full,0,'gpu_resident_copy',0),
        ('cpu_offload',full,full,'cpu_offload',s['cpu_offload_seconds']*256),
        ('cpu_int8',full,s['quantized_host_bytes'],'int8_state',s['quantize_and_offload_seconds']*256),
        ('tokens_only',full,s['token_bytes'],'tokens_only',0),
        ('cpu_checkpoint_plus_gap',full,full+128*8,'sparse_checkpoint',s['cpu_offload_seconds']*256)]
 for name,gpu_b,host_b,latency_key,encode_seconds in specs:
  lru=collections.OrderedDict();misses=0
  for session in trace:
   if session not in lru:misses+=1
   else:lru.pop(session)
   lru[session]=True
   if len(lru)>hot:lru.popitem(last=False)
  if name=='gpu_resident':misses=0
  ms=s['methods'][latency_key]['median_restore_ms']
  # sparse_checkpoint's historical timer excludes loading its starting CPU checkpoint.
  if name=='cpu_checkpoint_plus_gap':ms+=s['methods']['cpu_offload']['median_restore_ms']
  gpu_bytes=256*full if name=='gpu_resident' else hot*full
  host_bytes=256*host_b
  methods[name]={'gpu_bytes':gpu_bytes,'cpu_bytes':host_bytes,'total_storage_bytes':gpu_bytes+host_bytes,
                'fits_quota':gpu_bytes<=quota and host_bytes<=report['cpu_quota_bytes'],
                'misses':misses,'hot_full_slots':hot,'miss_restore_ms':ms,
                'serial_restore_seconds':misses*ms/1000,'initial_encode_or_offload_seconds':encode_seconds,
                'serial_total_including_setup_seconds':misses*ms/1000+encode_seconds,
                'initial_payload_write_bytes':host_bytes,
                'restore_payload_read_bytes':misses*host_b}
 report['models'][model]={'state_bytes':full,'quantized_state_bytes':s['quantized_host_bytes'],
                         'token_bytes':s['token_bytes'],'methods':methods}
out=ROOT/'research/phase3c/storage_simulation.json';out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({m:{k:[v['fits_quota'],v['misses'],v['serial_restore_seconds']] for k,v in r['methods'].items()} for m,r in report['models'].items()},indent=2))
