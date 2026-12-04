"""CUDA profiling and paired request timing after the packed-path acceptance gate."""
import argparse
import gc
import random
import time

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from analyze_phase3a import verify_seal
from phase3a_dynamic import Session, make_plan, state_bytes
from phase3a_run import Guard
from phase3b0_block import feed_block, local_scan
from phase3b0_run import CAL, TOL
from phase3b0r_gate import load, read, setup, width_plan
from phase3b0r_packed import PackedSession, buffer_bytes, narrow_cache, pack_model, widen_cache
from review_provenance import ROOT, capture, seal, sha, write
from runtime import assert_close


def synchronize(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    output=fn()
    b.record()
    torch.cuda.synchronize()
    return output,{'wall':time.perf_counter()-start,'stream':a.elapsed_time(b)/1000.}


def split(ids,prefix,gap,post):
    end=prefix+gap
    return ids[:,:prefix],ids[:,prefix:end],ids[:,end:end+post]


def request(model,full,logical,segments,strategy,*,quality=False,components=False):
    prefix,gap,post=segments
    stage_times={}
    def run_stage(name,fn):
        if not components:
            return fn()
        result,stage_times[name]=synchronize(fn)
        return result

    static = strategy in {'static','packed_full','static_only'}
    dynamic = strategy in {'physical','physical_preserve','recompute','local_replay'}
    capacity = sum(t.shape[1] for t in segments)
    dense = (PackedSession if static else Session)(capacity,full)
    run_stage('prefill',lambda:dense.feed(model,prefix))
    if dynamic:
        current=run_stage('narrow_layout',lambda:narrow_cache(model,dense))
    else:
        current=dense
        if strategy=='logical':
            run_stage('narrow_layout',lambda:dense.select(logical))

    compact_bytes=state_bytes(current)
    full_bytes=state_bytes(dense) if dynamic else 0
    token_buffer=run_stage('record_allocate',lambda:torch.empty_like(gap)) if strategy=='recompute' else None
    traces=current.record() if strategy=='local_replay' else None
    def decode(session,tokens,record=None):
        logits=[]
        for i, token in enumerate(tokens.split(1,dim=1)):
            if record is not None:
                record[:,i:i+1].copy_(token)
            prediction=session.feed(model,token)
            if quality:
                logits.append(prediction[0,0])
        return torch.stack(logits) if quality else None

    at_gap=run_stage('gap',lambda:decode(current,gap,token_buffer))
    token_bytes=0 if token_buffer is None else token_buffer.numel()*token_buffer.element_size()
    hidden_bytes=0 if traces is None else sum(t.numel()*t.element_size() for h in traces.values() for t in h)
    if traces is not None:
        current.trace=None
        dense=run_stage('restore',lambda:local_scan(model,dense,current,traces,full))
    elif token_buffer is not None:
        run_stage('restore',lambda:feed_block(model,dense,token_buffer,last_only=True))
    elif dynamic:
        run_stage('widen_layout',lambda:widen_cache(model,dense,current))
    elif strategy=='logical':
        run_stage('widen_layout',lambda:dense.select(full))
    del current, traces, token_buffer
    at_post=run_stage('post',lambda:decode(dense,post))
    return {'components':stage_times,'active_cache_bytes':compact_bytes,'retained_full_cache_bytes':full_bytes,
            'token_bytes':token_bytes,'hidden_bytes':hidden_bytes,
            'gap_logits':at_gap,'post_logits':at_post}


def summary_shapes(model):
    m=model.backbone.layers[0].mixer
    p=m.packed
    return {'layers':len(model.backbone.layers),'native_heads':m.nheads,'heads':p.nheads,'bc_groups':p.groups,
            'd_state':p.d_state,'head_dim':p.headdim,'d_conv':p.d_conv,
            'input_projection':list(p.in_weight.shape),'output_projection':list(p.out_weight.shape),
            'conv':list(p.conv_weight.shape),'state':[1,p.nheads,p.headdim,p.d_state]}


def profile_tier(model,full,logical,segments,selection,out):
    batches={}
    guard=Guard()
    for name,keep in (('full',False),('logical',False),('physical',False),('physical_preserve',True),('packed_full',False)):
        guard.check()
        pack_model(model,{} if name=='packed_full' else selection,keep)
        prefix,gap,_=segments
        base=(PackedSession if name=='packed_full' else Session)(prefix.shape[1]+64,full)
        base.feed(model,prefix)
        actual=narrow_cache(model,base) if name.startswith('physical') else base
        if name=='logical':
            actual.select(logical)
        for token in gap[:,:3].split(1,dim=1):
            actual.feed(model,token)
        def decode8():
            for token in gap[:,:8].split(1,dim=1):
                actual.feed(model,token)
        steady=[synchronize(decode8)[1] for _ in range(3)]
        def decode4():
            for token in gap[:,3:7].split(1,dim=1):
                actual.feed(model,token)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as p:
            decode4()
            torch.cuda.synchronize()
        phases=[{'op':e.key,'count':e.count,'self_cpu_us':e.self_cpu_time_total,
                 'self_cuda_us':e.self_device_time_total,'self_cpu_memory':e.self_cpu_memory_usage,
                 'self_cuda_memory':e.self_device_memory_usage,'input_shapes':e.input_shapes}
                for e in p.key_averages(group_by_input_shape=True)]
        batches[name]={'steps':4,'operations':phases,'resident_tier':summary_shapes(model),
                       'unprofiled_8_steps':steady,
                       'physical_cache_bytes':state_bytes(actual),'tier_bytes':buffer_bytes(model)}
        write(out/'operators.json',batches)
    return batches


class Standalone(nn.Module):
    def __init__(self, layer, packed):
        super().__init__()
        self.layer,self.packed=layer,packed

    def forward(self, hidden, *, inference_params, **kwargs):
        states=inference_params.key_value_memory_dict
        if inference_params.seqlen_offset==0:
            states[self.layer]=self.packed.allocate(hidden)
            return self.packed.prefill(hidden,*states[self.layer])
        return self.packed.step(hidden,*states[self.layer])


def unique_model_bytes(model):
    storages={}
    for t in (*model.parameters(),*model.buffers()):
        s=t.untyped_storage()
        storages[s.data_ptr()]=s.nbytes()
    return sum(storages.values())


def latency_visit(model,full,logical,segments,name):
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    baseline=torch.cuda.memory_allocated()
    row,seconds=synchronize(lambda:request(model,full,logical,segments,name))
    row.pop('gap_logits');row.pop('post_logits')
    return {**row,**seconds,'allocated_baseline':baseline,'allocated_peak':torch.cuda.max_memory_allocated(),
            'model_storage_bytes':unique_model_bytes(model)}


def score(logits,targets):
    return torch.nn.functional.cross_entropy(logits,targets,reduction='none').double().mean().item()


def formal(model,full,order,rows,cfg,out):
    rng=random.Random(cfg['seed'])
    guard=Guard()
    tokens=[torch.tensor(r['tokens'],device='cuda')[None] for r in rows[:cfg['requests']]]
    timings, components, quality, models = [],[],[],[]
    first=cfg['cases'][0]
    native_shape=split(tokens[0],cfg['prefix'],first['gap'],cfg['post'])
    guard.check()
    latency_visit(model,full,full,native_shape,'full')
    clean_native=latency_visit(model,full,full,native_shape,'full')
    write(out/'native_only_memory.json',clean_native)
    for case in cfg['cases']:
        plan,selection=width_plan(model,order,case['fraction'])
        gap=case['gap']
        visits=[split(ids,cfg['prefix'],gap,cfg['post']) for ids in tokens]
        native_strategies=['full','logical','static','physical','recompute','local_replay'] if gap==128 else ['full','physical','recompute']
        # The packed tier is built before the request. The original model stays resident in dynamic arms.
        for layer in model.backbone.layers:
            layer.mixer.packed=None
        torch.cuda.reset_peak_memory_stats()
        before=torch.cuda.memory_allocated()
        _,packing=synchronize(lambda:pack_model(model,selection))
        models.append({'case':case['name'],'tier_bytes':buffer_bytes(model),'pack_seconds':packing,
                       'pack_peak_extra_bytes':torch.cuda.max_memory_allocated()-before,'shapes':summary_shapes(model)})
        for i,name in enumerate(native_strategies):
            guard.check()
            for _ in range(cfg['warmups']):
                warm=latency_visit(model,full,plan,visits[-1],name)
                timings.append({'case':case['name'],'strategy':name,'warmup':True,'row':len(visits)-1,**warm})
        for i, seg in enumerate(visits):
            permutation=native_strategies[:]
            rng.shuffle(permutation)
            for name in permutation:
                guard.check()
                timings.append({'case':case['name'],'strategy':name,'warmup':False,'row':i,
                                'input_sha256':rows[i]['input_sha256'],**latency_visit(model,full,plan,seg,name)})
                write(out/'timings.json',timings)
            print(case['name'],i+1,'/',len(visits),flush=True)
        for name in native_strategies:
            guard.check()
            c=request(model,full,plan,visits[0],name,components=True)
            components.append({'case':case['name'],'strategy':name,'input_sha256':rows[0]['input_sha256'],**c})
        for i, ids in enumerate(tokens[:(4 if gap==128 else 2)]):
            guard.check()
            start=cfg['prefix'];stop=start+gap
            f=None
            for name in native_strategies:
                result=request(model,full,plan,visits[i],name,quality=True)
                g,p=result['gap_logits'],result['post_logits']
                if name=='full':
                    f=p
                if name=='recompute':
                    assert_close(p,f,TOL)
                quality.append({'case':case['name'],'strategy':name,'row':i,'input_sha256':rows[i]['input_sha256'],
                                'gap_nll':score(g,ids[0,start+1:stop+1]),
                                'post_nll':score(p,ids[0,stop+1:stop+cfg['post']+1])})
            write(out/'quality.json',quality)

    main=cfg['cases'][0]
    plan,selection=width_plan(model,order,main['fraction'])
    main_inputs=[split(t,cfg['prefix'],main['gap'],cfg['post']) for t in tokens]
    for name,chosen,keep in (('packed_full',{},False),('physical_preserve',selection,True),('static_only',selection,False)):
        guard.check()
        pack_model(model,chosen,keep)
        tier=buffer_bytes(model)
        if name=='static_only':
            # Dropping the full mixers gives an independently resident, fixed-width model.
            for i,layer in enumerate(model.backbone.layers):
                layer.mixer=Standalone(i,layer.mixer.packed)
        timings.append({'case':main['name'],'strategy':name,'warmup':True,'row':len(main_inputs)-1,
                        **latency_visit(model,full,plan,main_inputs[-1],name)})
        for i,seg in enumerate(main_inputs):
            guard.check()
            timings.append({'case':main['name'],'strategy':name,'warmup':False,'row':i,
                            'input_sha256':rows[i]['input_sha256'],**latency_visit(model,full,plan,seg,name)})
            write(out/'timings.json',timings)
        c=request(model,full,plan,main_inputs[0],name,components=True)
        components.append({'case':main['name'],'strategy':name,'input_sha256':rows[0]['input_sha256'],**c,
                           'tier_bytes':tier})
        start=cfg['prefix']; stop=start+main['gap']
        for i,ids in enumerate(tokens[:4]):
            guard.check()
            result=request(model,full,plan,main_inputs[i],name,quality=True)
            quality.append({'case':main['name'],'strategy':name,'row':i,'input_sha256':rows[i]['input_sha256'],
                            'gap_nll':score(result['gap_logits'],ids[0,start+1:stop+1]),
                            'post_nll':score(result['post_logits'],ids[0,stop+1:stop+cfg['post']+1])})
        write(out/'quality.json',quality)
    write(out/'components.json',components)
    write(out/'tiers.json',models)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--model',required=True)
    p.add_argument('--gate',required=True);p.add_argument('--output',required=True)
    p.add_argument('--stage',choices=('profile','formal'),required=True)
    args=p.parse_args()
    cfg=read(ROOT/args.config)
    gate=ROOT/args.gate
    verify_seal(gate)
    assert read(gate/'summary.json')['status']=='PASS'
    assert read(gate/'summary.json')['model']==args.model
    assert read(gate/'provenance.json')['critical_file_sha256']['src/phase3b0r_packed.py']==sha(ROOT/'src/phase3b0r_packed.py')
    setup(cfg,args.model)
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=False)
    write(out/'provenance.json',capture({**cfg,**vars(args)},[args.config,cfg['data'],CAL[args.model],
          args.gate+'/seal.json','PHASE3B0R_PROTOCOL.md'],models=[args.model]))
    model,order,rows=load(cfg,args.model)
    full=make_plan(model)
    if args.stage=='profile':
        plan,selection=width_plan(model,order,cfg['cases'][0]['fraction'])
        inputs=split(torch.tensor(rows[0]['tokens'],device='cuda')[None],cfg['prefix'],32,cfg['post'])
        profile_tier(model,full,plan,inputs,selection,out)
    else:
        formal(model,full,order,rows,cfg,out)
    write(out/'summary.json',{'status':'PASS','model':args.model,'stage':args.stage})
    seal(out)


if __name__=='__main__':
    main()
