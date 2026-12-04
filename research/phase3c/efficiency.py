"""Native CUDA gates and equally optimized graph/eager width microbenchmarks."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from phase3a_dynamic import Session, make_plan, state_bytes
from phase3a_run import Guard
from phase3b0r_gate import setup, width_plan
from phase3b0_run import CAL,TOL,measure
from phase3b0r_packed import PackedSession,attach,pack_model,narrow_cache,buffer_bytes
from review_provenance import capture,write,seal,sha
from runtime import assert_close


def copied(session):
    return {i:tuple(t.clone() for t in v) for i,v in session.cache.items()}


def reset(session,cache):
    for i,pair in session.cache.items():
        for a,b in zip(pair,cache[i]):
            a.copy_(b)


def call(model,session,tokens):
    return model(tokens,inference_params=session.params,num_last_tokens=1).logits


def snapshot_gate(model,actual,reference,tokens,steps):
    a,b=[],[]
    for k in range(steps):
        a.append(call(model,actual,tokens[:,k:k+1]).clone())
        b.append(call(model,reference,tokens[:,k:k+1]).clone())
    return assert_close(torch.cat(a,dim=1),torch.cat(b,dim=1),TOL)


def cache_gate(model,actual,reference,packed):
    checks=[]
    for i,(a,b) in actual.cache.items():
        cv,ss=reference.cache[i]
        if packed:
            tier=model.backbone.layers[i].mixer.packed
            cv=cv.index_select(1,tier.conv_ids)
            ss=ss.index_select(1,tier.head_ids)
        checks.extend((assert_close(a,cv,TOL),assert_close(b,ss,TOL)))
    return checks


def graph_gate(model,session,tokens,steps):
    static=tokens[:,:1].clone()
    boundary=copied(session)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call(model,session,static)
    torch.cuda.current_stream().wait_stream(stream)
    reset(session,boundary)
    graph=torch.cuda.CUDAGraph()
    start=time.perf_counter()
    with torch.cuda.graph(graph):
        output=call(model,session,static)
    torch.cuda.synchronize()
    capture_time=time.perf_counter()-start
    reset(session,boundary)
    expected=[]
    for k in range(steps):
        expected.append(call(model,session,tokens[:,k:k+1]).clone())
    final=copied(session)
    reset(session,boundary)
    actual=[]
    for k in range(steps):
        static.copy_(tokens[:,k:k+1])
        graph.replay()
        actual.append(output.clone())
    checks={'logits':assert_close(torch.cat(actual,dim=1),torch.cat(expected,dim=1),TOL),
            'cache':[assert_close(t,final[i][j],TOL) for i,v in session.cache.items() for j,t in enumerate(v)]}
    reset(session,boundary)
    return graph,static,output,capture_time,checks


def suite(model,order,cfg,ids,dtype,batch,guard,out):
    model.to(dtype=dtype)
    full=make_plan(model)
    prefix=ids[:,:cfg['prefix']]
    continuation=ids[:,cfg['prefix']:cfg['prefix']+cfg['timing_steps']]
    native=Session(10000,full)
    call(model,native,prefix)
    native.params.seqlen_offset=cfg['prefix']
    start=copied(native)
    rows=[]
    for fraction in cfg['widths']:
        guard.check()
        row={'dtype':str(dtype),'batch':batch,'width':fraction}
        try:
            plan,selection=width_plan(model,order,fraction)
            _,packing=measure(lambda:pack_model(model,selection))
            packed=narrow_cache(model,native)
            logical=native.branch();logical.select(plan)
            row['eager_gate']=snapshot_gate(model,packed,logical,continuation,cfg['gate_steps'])
            row['eager_cache_gate']=cache_gate(model,packed,logical,True)
            row['state_bytes']=state_bytes(packed)
            row['tier_bytes']=buffer_bytes(model)
            row['pack_seconds']=packing['wall_seconds']
            modes=[('packed',packed)]
            if fraction==1.:
                n=native.branch();reset(n,start)
                modes.append(('native',n))
            row['timing']={}
            for name,session in modes:
                boundary=copied(session)
                graph,static,output,capture_seconds,gate=graph_gate(model,session,continuation,cfg['gate_steps'])
                measurements={}
                for mode in ('eager','graph'):
                    values=[]
                    def run():
                        for k in range(cfg['timing_steps']):
                            if mode=='eager':
                                call(model,session,continuation[:,k:k+1])
                            else:
                                static.copy_(continuation[:,k:k+1])
                                graph.replay()
                    run();torch.cuda.synchronize()
                    for _ in range(cfg['repeats']):
                        guard.check();reset(session,boundary)
                        torch.cuda.reset_peak_memory_stats()
                        _,elapsed=measure(run)
                        values.append({**elapsed,'peak_allocated':torch.cuda.max_memory_allocated(),
                                       'allocated':torch.cuda.memory_allocated()})
                    measurements[mode]=values
                row['timing'][name]={'capture_seconds':capture_seconds,'graph_gate':gate,'modes':measurements,
                                     'graph_output_bytes':output.numel()*output.element_size()}
                del graph,static,output
            row['status']='PASS'
        except Exception as exc:
            row['status']='FAIL';row['error']=repr(exc)
            print('gate failure',str(dtype),batch,fraction,repr(exc),flush=True)
        rows.append(row)
        write(out/'current-rows.json',rows)
        gc.collect()
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'research/phase3c/config.json').read_text())
    setup(cfg,a.model)
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
    source=str(Path(__file__).relative_to(ROOT))
    write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3c/config.json',
          'research/phase3c/PROTOCOL.md',source,cfg['data'],CAL[a.model]],models=[a.model]))
    model=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/a.model),device='cuda',dtype=torch.float32).eval()
    attach(model)
    orders=json.loads((ROOT/CAL[a.model]).read_text())['orders']
    docs=[json.loads(l) for l in (ROOT/cfg['data']).read_text().splitlines()]
    guard=Guard();results=[]
    for dtype in cfg['dtypes']:
        for batch in cfg['batches']:
            guard.check()
            ids=torch.tensor([docs[i%len(docs)]['tokens'] for i in range(batch)],device='cuda')
            results+=suite(model,orders,cfg,ids,getattr(torch,dtype),batch,guard,out)
            write(out/'rows.json',results)
            print(a.model,dtype,batch,'done',flush=True)
    write(out/'summary.json',{'status':'PASS_WITH_RECORDED_GATE_FAILURES' if any(r['status']=='FAIL' for r in results) else 'PASS',
                             'model':a.model,'conditions':len(results),'accepted':sum(r['status']=='PASS' for r in results)})
    seal(out)


if __name__=='__main__':main()
