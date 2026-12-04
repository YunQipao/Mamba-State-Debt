"""Summarize sealed physical-width latency, quality and allocation evidence."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from analyze_phase3a import verify_seal
from review_audit_metadata import execution_metadata


MODELS=('130m','370m')
MAIN='w83-g128'
STRATEGY_LABEL={
    'full':'Native Full','logical':'Logical','static':'Static packed','physical':'Dynamic / natural',
    'recompute':'Dynamic / recompute','local_replay':'Exact local replay','packed_full':'Packed Full',
    'static_only':'Static only','physical_preserve':'Full Conv history',
}


def read(path):
    return json.loads(path.read_text())


def median(rows,key):
    return statistics.median(r[key] for r in rows)


def stats(values):
    data=np.asarray(values,dtype=np.float64)
    rng=np.random.default_rng(340175)
    draws=data[rng.integers(len(data),size=(20000,len(data)))]
    lo,hi=np.quantile(np.median(draws,axis=1),(.025,.975))
    return {'median':float(np.median(data)),'ci95':[float(lo),float(hi)],'observations':len(data)}


def analyze_formal(path):
    verify_seal(path)
    prov=read(path/'provenance.json')
    cfg=prov['config']
    raw=read(path/'timings.json')
    q=read(path/'quality.json')
    stages=read(path/'components.json')
    memory=read(path/'native_only_memory.json')
    tiers={row['case']:row for row in read(path/'tiers.json')}
    results=[]
    for case in cfg['cases']:
        name,gap=case['name'],case['gap']
        cohort=[r for r in raw if not r['warmup'] and r['case']==name]
        baseline={r['row']:r for r in cohort if r['strategy']=='full'}
        qo={r['row']:r for r in q if r['case']==name and r['strategy']=='full'}
        native_states=next(r['components'] for r in stages if r['case']==name and r['strategy']=='full')
        dynamic=next(r['components'] for r in stages if r['case']==name and r['strategy']=='physical')
        scheduled=next(r['components'] for r in stages if r['case']==name and r['strategy']=='recompute')
        can_save=native_states['gap']['wall']-dynamic['gap']['wall']
        record_extra=max(0,scheduled['gap']['wall']-dynamic['gap']['wall'])
        budget=can_save-record_extra-scheduled['record_allocate']['wall']-scheduled['narrow_layout']['wall']-scheduled['restore']['wall']
        for strategy in dict.fromkeys(r['strategy'] for r in cohort):
            rows=[r for r in cohort if r['strategy']==strategy]
            assert len(rows)==cfg['requests'] and len({r['row'] for r in rows})==len(rows)
            assert all(r['input_sha256']==baseline[r['row']]['input_sha256'] for r in rows)
            quality=[r for r in q if r['case']==name and r['strategy']==strategy]
            assert all(r['input_sha256']==qo[r['row']]['input_sha256'] for r in quality)
            breakdown=next(r for r in stages if r['case']==name and r['strategy']==strategy)
            phase=breakdown['components']
            paired=stats([1-r['wall']/baseline[r['row']]['wall'] for r in rows])
            warmup=next(r['wall'] for r in raw if r['case']==name and r['strategy']==strategy and r['warmup'])
            results.append({'case':name,'gap':gap,'strategy':strategy,'wall':median(rows,'wall'),
                            'stream':median(rows,'stream'),'first_warmup_wall':warmup,'relative_gain':paired,
                            'gap_ms_per_token':1000*phase['gap']['wall']/gap,
                            'gap_tokens_per_second':gap/phase['gap']['wall'],
                            'gap_nll_delta':statistics.mean(r['gap_nll']-qo[r['row']]['gap_nll'] for r in quality),
                            'post_nll_delta':statistics.mean(r['post_nll']-qo[r['row']]['post_nll'] for r in quality),
                            'quality_units':len(quality),'active_cache_bytes':rows[0]['active_cache_bytes'],
                            'retained_full_cache_bytes':rows[0]['retained_full_cache_bytes'],
                            'token_bytes':rows[0]['token_bytes'],'hidden_bytes':rows[0]['hidden_bytes'],
                            'peak_bytes':max(r['allocated_peak'] for r in rows),
                            'resident_storage_bytes':rows[0]['model_storage_bytes'],
                            'measured_seconds':{p:v['wall'] for p,v in phase.items()},
                            'budget_seconds':budget if strategy=='recompute' else None,
                            'gap_saving_seconds':can_save if strategy=='recompute' else None,
                            'estimated_token_copy_seconds':record_extra if strategy=='recompute' else None})
    return {'git_commit':prov['git_commit'],'native_only_memory':memory,'tiers':tiers,'results':results}


def analyze_profile(path):
    verify_seal(path)
    summary={}
    for strategy,pack in read(path/'operators.json').items():
        ops=pack['operations']
        def cpu(names):
            return sum(x['self_cpu_us'] for x in ops if x['op'] in names)
        def gpu(pattern):
            return sum(x['self_cuda_us'] for x in ops if pattern in x['op'])
        summary[strategy]={
            'warm_ms_per_token':median(pack['unprofiled_8_steps'],'wall')*125,
            'cuda_ms_per_token':median(pack['unprofiled_8_steps'],'stream')*125,
            'steps':pack['steps'],'cache_bytes':pack['physical_cache_bytes'],
            'launches':sum(x['count'] for x in ops if x['op'] in {'cudaLaunchKernel','cuLaunchKernel'}),
            'device_sync_calls':sum(x['count'] for x in ops if x['op'] in {'cudaDeviceSynchronize','cudaStreamSynchronize'}),
            'registered_copy_cpu_us':cpu({'aten::index','aten::index_select','aten::index_copy_','aten::copy_',
                                         'aten::contiguous','aten::_unique2','aten::gather'}),
            'matrix_cpu_us':cpu({'aten::mm','aten::mv','aten::addmm'}),
            'allocation_cpu_us':cpu({'aten::empty','aten::empty_strided','aten::new_empty','aten::empty_like'}),
            'conv_kernel_us':gpu('void causal_conv1d_update_kernel'),
            'ssm_kernel_us':gpu('_selective_scan_update_kernel'),
            'norm_kernel_us':gpu('_layer_norm_fwd_1pass_kernel'),
            'positive_self_alloc_bytes':sum(max(0,x['self_cuda_memory']) for x in ops),
            'linear_shapes':sorted({json.dumps(x['input_shapes']) for x in ops if x['op'] in {'aten::mm','aten::addmm'}}),
        }
    return summary


def analyze_strong_control(results, model):
    supplemental=results/f'control-{model}'
    verify_seal(supplemental)
    original=read(results/f'formal-{model}'/'timings.json')
    extra=read(supplemental/'timings.json')
    rec=[r for r in original if not r['warmup'] and r['strategy']=='recompute']
    natural=[r for r in original if not r['warmup'] and r['strategy']=='physical']
    strong=[r for r in original if not r['warmup'] and r['strategy']=='packed_full']+extra
    summary={}
    for case in dict.fromkeys(r['case'] for r in rec):
        control={r['row']:r for r in strong if r['case']==case}
        probes=[r for r in rec if r['case']==case]
        no_recovery=[r for r in natural if r['case']==case]
        assert len(control)==len(probes)==len(no_recovery)
        assert all(r['input_sha256']==control[r['row']]['input_sha256'] for r in probes+no_recovery)
        summary[case]={'packed_full_seconds':median(control.values(),'wall'),
                       'relative_recompute_gain':stats([1-r['wall']/control[r['row']]['wall'] for r in probes]),
                       'relative_natural_gain':stats([1-r['wall']/control[r['row']]['wall'] for r in no_recovery])}
    return summary


def plots(data,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(2,2,figsize=(10.2,7.2),layout='constrained')
    codes={'full':'F','logical':'L','static':'S','physical':'D','recompute':'R','local_replay':'E',
           'packed_full':'PF','static_only':'SO','physical_preserve':'HC'}
    for m,(quality,memory) in zip(MODELS,axes):
        formal=data['formal'][m]
        rows=[]
        for r in formal['results']:
            if r['case']!=MAIN or r['strategy']=='static':
                continue
            peak=formal['native_only_memory']['allocated_peak'] if r['strategy']=='full' else r['peak_bytes']
            loss=r['post_nll_delta']
            # Roundoff-level quality jitter should not decide economic dominance.
            objective=(r['wall'],round(loss,5),peak)
            rows.append({**r,'peak_bytes':peak,'objective':objective})
        frontier=[a['strategy'] for a in rows if not any(
            b['objective']!=a['objective'] and all(x<=y for x,y in zip(b['objective'],a['objective']))
            for b in rows)]
        formal['pareto_main']=frontier
        for r in rows:
            code=codes[r['strategy']]
            efficient=r['strategy'] in frontier
            colour='#237d60' if efficient else '#275c9c'
            marker='D' if efficient else 'o'
            x=r['wall'];loss=r['post_nll_delta'];mb=r['peak_bytes']/2**20
            quality.scatter(x,loss,color=colour,s=30,marker=marker)
            memory.scatter(x,mb,color=colour,s=30,marker=marker)
            offsets={'F':(3,13),'PF':(-19,-15),'R':(8,7),'D':(9,-13),'HC':(6,10),'SO':(5,3),'E':(10,2)}
            for ax,y in ((quality,loss),(memory,mb)):
                shift=offsets.get(code,(5,3))
                if m=='130m' and ax is quality:
                    shift={'D':(-14,21),'HC':(14,24),'R':(8,-18),'PF':(-30,-17),'E':(6,-6)}.get(code,shift)
                leader={'arrowstyle':'-','color':'#89949d','lw':.65} if code not in ('SO','L') else None
                ax.annotate(code,(x,y),xytext=shift,textcoords='offset points',fontsize=8,arrowprops=leader)
        quality.axhline(.02,ls='--',lw=1,color='#8e827b')
        quality.set_ylabel('W8 ΔNLL (nats/token)')
        memory.set_ylabel('PyTorch peak allocation (MiB)')
        for ax in (quality,memory):
            ax.set_xlabel('E2E median request time (s)')
            ax.margins(.15,.22)
            ax.spines[['top','right']].set_visible(False)
        quality.set_title('Mamba2-'+m.upper(),loc='left')
    fig.suptitle('A100 · 83% width, 128-token gap · diamonds mark the 3-objective frontier')
    fig.supxlabel('F native full · PF packed full · L logical · D natural · HC full Conv history\n'
                  'R full-gap recompute · E exact local replay · SO standalone static',fontsize=9)
    fig.savefig(destination/'latency-quality-memory.png',dpi=190)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    data={'formal':{m:analyze_formal(args.results/f'formal-{m}') for m in MODELS},
          'profiles':{m:analyze_profile(args.results/f'profile-{m}') for m in MODELS},
          'strong_full_controls':{m:analyze_strong_control(args.results,m) for m in MODELS},
          'analysis_execution':execution_metadata(__file__,numpy_version=np.__version__)}
    plots(data,args.output)
    (args.output/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with (args.output/'effects.csv').open('w',newline='') as stream:
        columns=['case','gap','strategy','wall','gap_ms_per_token','gap_nll_delta','post_nll_delta','quality_units',
                 'peak_bytes','resident_storage_bytes','active_cache_bytes','retained_full_cache_bytes','token_bytes','hidden_bytes']
        writer=csv.DictWriter(stream,fieldnames=['model',*columns,'gain_median','gain_ci95'],lineterminator='\n')
        writer.writeheader()
        for model,panel in data['formal'].items():
            for r in panel['results']:
                writer.writerow({'model':model,**{k:r[k] for k in columns},'gain_median':r['relative_gain']['median'],
                                 'gain_ci95':r['relative_gain']['ci95']})


if __name__=='__main__':
    main()
