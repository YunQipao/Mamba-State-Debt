"""Descriptive, document-paired summaries; this is not independent confirmation."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research-redesign'
RAW=ROOT/'results/redesign'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(v):return float(np.mean(v))
def ci(v):
    a=np.asarray(v,dtype=float);r=np.random.default_rng(624017)
    lo,hi=np.quantile(a[r.integers(len(a),size=(20000,len(a)))].mean(1),[.025,.975])
    return {'mean':mean(a),'ci95':[float(lo),float(hi)],'units':len(a)}
def verify(path):
    seal=read(path/'seal.json')['files']
    for name,item in seal.items():assert sha(path/name)==item['sha256'],name
    provenance=read(path/'provenance.json')
    for name,item in provenance['artifact_sha256'].items():
        if name.startswith('research-redesign/'):
            blob=subprocess.check_output(['git','-C',str(ROOT),'show',provenance['git_commit']+':'+name])
            assert hashlib.sha256(blob).hexdigest()==item['sha256'],name
    return sha(path/'seal.json')
def losses(r):
    gap=mean(np.array(r['gap_nll'])-np.array(r['full_gap_nll']))
    post=mean(np.array(r['post_nll']['natural'][:8])-np.array(r['full_post_nll'][:8]))
    return gap,post


report={'scope':'Previously viewed 12 documents/model, first 4 discovery and next 8 internal holdout; unadjusted descriptive CI only.',
        'source_sha256':sha(Path(__file__)),'numpy':np.__version__,'models':{},'seal_sha256':{}}
for model in ('130m','370m'):
    path=RAW/('ab-'+model);report['seal_sha256'][path.name]=verify(path)
    rows=read(path/'rows.json');assert len(rows)==84 and len({r['id'] for r in rows})==12
    by={(r['row'],r['policy']):r for r in rows};names=list(dict.fromkeys(r['policy'] for r in rows))
    assert all(len({by[i,p]['head_tokens_removed'] for p in names})==1 for i in range(12))
    selected=min([p for p in names if p!='prefix_proxy'],key=lambda p:mean([sum(losses(by[i,p])) for i in range(4)]))
    table={}
    for p in names:
        rr=[by[i,p] for i in range(4,12)];gg=[by[i,'gradient'] for i in range(4,12)]
        gap,post=zip(*(losses(r) for r in rr))
        table[p]={'gap_delta_nll':ci(gap),'w8_delta_nll':ci(post),
                  'gap_vs_gradient':ci([losses(r)[0]-losses(g)[0] for r,g in zip(rr,gg)]),
                  'w8_vs_gradient':ci([losses(r)[1]-losses(g)[1] for r,g in zip(rr,gg)]),
                  'gap_speedup_fraction':ci([1-r['gap_seconds']/r['full_gap_seconds'] for r in rr]),
                  'median_pack_ms':1000*float(np.median([r['pack_seconds'] for r in rr])),
                  'median_split_merge_ms':1000*float(np.median([r['split_seconds']+r['join_seconds'] for r in rr])),
                  'active_bytes':rr[0]['active_bytes'],'dormant_bytes_with_maps':rr[0]['dormant_bytes_including_maps']}
    oracle=[]
    for i in range(4,12):
        p=min(names,key=lambda p:sum(losses(by[i,p])))
        oracle.append({'row':i,'choice':p,'gap_delta':losses(by[i,p])[0],'w8_delta':losses(by[i,p])[1]})
    geometry={}
    for p in ('gradient','late'):
        rr=[by[i,p] for i in range(4,12)]
        geometry[p]={}
        for which in ('active','paused'):
            key='full_'+which+'_oracle'
            gains=[mean(np.array(r['post_nll'][key][:8])-np.array(r['post_nll']['natural'][:8])) for r in rr]
            norms=[mean([g[which] for g in r['geometry'].values() if g[which] is not None]) for r in rr]
            geometry[p][which]={'oracle_minus_natural_w8':ci(gains),'median_state_relative_l2':float(np.median(norms)),
                                'pearson_norm_vs_w8':float(np.corrcoef(norms,[losses(r)[1] for r in rr])[0,1])}
        if p=='late':
            first=2*len(rr[0]['geometry'])//3
            geometry[p]['max_upstream_active_relative_l2']=max(r['geometry'][str(i)]['active'] for r in rr for i in range(first))
    path=RAW/('storage-'+model);report['seal_sha256'][path.name]=verify(path)
    storage=read(path/'measurements.json')
    for m in storage['methods'].values():m['median_restore_ms']=1000*float(np.median([t['wall_seconds'] for t in m['timing']]))
    report['models'][model]={'policies':table,'discovery_selected':selected,'oracle':oracle,'geometry':geometry,'storage':storage}
events=[json.loads(s) for s in (RAW/'queue/events.jsonl').read_text().splitlines()]
exits=[x for x in events if x['event']=='exit'];starts=[x for x in events if x['event']=='start']
telemetry=[json.loads(s) for s in (RAW/'telemetry.jsonl').read_text().splitlines()]
telemetry=[x for x in telemetry if x.get('status')=='ok'];covered=active=0
for x,y in zip(telemetry,telemetry[1:]):
    dt=min(y['unix_time']-x['unix_time'],3)
    if x['gpu_process_count']==1:covered+=dt;active+=dt*x['utilization_percent']/100
resources={'queue_seconds':sum(x['seconds'] for x in exits),
           'successful_seconds':sum(x['seconds'] for x in exits if not x['returncode']),
           'recorded_idle_wait_seconds':sum(x['wait_seconds'] for x in starts),
           'failures':sum(bool(x['returncode']) for x in exits),
           'contention_exits':sum(x['contention'] for x in exits),
           'single_process_nvml_covered_seconds':covered,'estimated_active_equivalent_seconds':active,
           'sampled_peak_gpu_mib':max(x['memory_used_mib'] for x in telemetry),
           'scope':'Queue wall includes imports/loading/compilation/CPU; NVML utilization integration is an estimate. Gaps clipped at 3 sec; recorded waiting includes fixed 5-sec guards.'}
report['resources']=resources
(RAW/'resources.json').write_text(json.dumps(resources,indent=2)+'\n')
(OUT/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({m:{'selected':v['discovery_selected'],'quality':{p:[x['gap_delta_nll']['mean'],x['w8_delta_nll']['mean'],x['gap_speedup_fraction']['mean']] for p,x in v['policies'].items()},'geometry':v['geometry'],
                       'storage':{k:{'ms':s['median_restore_ms'],'delta':s['post_delta_nll']} for k,s in v['storage']['methods'].items()}} for m,v in report['models'].items()},indent=2))
