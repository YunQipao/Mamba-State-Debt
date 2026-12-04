"""Controlled state residency and ordinary recomputation/offload baselines."""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from phase3a_dynamic import Session,make_plan,state_bytes
from phase3a_run import Guard
from phase3b0_block import feed_block
from phase3b0_run import measure,TOL
sys.path.insert(0,str(ROOT/'scripts'))
from phase3b0r_gate import setup,load
from phase3b0r_packed import PackedSession,pack_model,buffer_bytes
from review_provenance import capture,write,seal
from runtime import assert_close


def read(p):return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();cfg=read(ROOT/args.config);setup(cfg,args.model)
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=False)
    write(out/'provenance.json',capture({**cfg,**vars(args)},[args.config,cfg['data'],'research-redesign/PROTOCOL.md',
          str(Path(__file__).relative_to(ROOT))],models=[args.model]))
    model,_,rows=load(cfg,args.model);pack_model(model,{})
    full=make_plan(model);guard=Guard()
    ids=torch.tensor(rows[0]['tokens'],device='cuda')[None];n,g,w=cfg['prefix'],cfg['gap'],cfg['post']
    initial=PackedSession(ids.shape[1],full);initial.feed(model,ids[:,:n])
    current=initial.branch()
    for t in ids[:,n:n+g].split(1,dim=1):current.feed(model,t)
    post=ids[:,n+g:n+g+w]
    def decode(s):return torch.stack([s.feed(model,t)[0,0] for t in post.split(1,dim=1)])
    reference=decode(current.branch())
    record={'input_sha256':rows[0]['input_sha256'],'state_bytes':state_bytes(current),
            'original_parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),
            'extra_packed_tier_bytes':buffer_bytes(model),
            'file_backend':'DPC project filesystem, warm file read; not local cold SSD',
            'token_bytes':(n+g)*ids.element_size(),'methods':{},'residency':{}}
    def tensors(cache):return [t for pair in cache.values() for t in pair]
    def size(cache):return sum(t.numel()*t.element_size() for t in tensors(cache))
    def restored(cache):
        s=PackedSession(ids.shape[1],full);s.params.seqlen_offset=n+g
        s.params.key_value_memory_dict={int(i):tuple(t.cuda(non_blocking=True) for t in pair) for i,pair in cache.items()}
        return s
    torch.cuda.synchronize();baseline=torch.cuda.memory_allocated()
    record['fixed_gpu_allocated_before_pool']=baseline
    pool=[current.branch() for _ in range(cfg['storage_sessions'])]
    torch.cuda.synchronize()
    record['residency']['gpu_16']={'measured_allocated_delta':torch.cuda.memory_allocated()-baseline,
                                  'tensor_bytes':sum(state_bytes(s) for s in pool)}
    del pool;gc.collect();torch.cuda.synchronize()
    cpu,copy_time=measure(lambda:{i:tuple(t.cpu().pin_memory() for t in pair) for i,pair in current.cache.items()})
    record['residency']['cpu_16_host_bytes']=size(cpu)*cfg['storage_sessions']
    baseline=torch.cuda.memory_allocated()
    host_pool=[{i:tuple(t.clone() for t in pair) for i,pair in cpu.items()} for _ in range(cfg['storage_sessions'])]
    record['residency']['cpu_16_measured_gpu_delta']=torch.cuda.memory_allocated()-baseline
    del host_pool
    record['cpu_offload_seconds']=copy_time['wall_seconds']
    path=out/'checkpoint.pt'
    _,save_time=measure(lambda:torch.save(cpu,path))
    record['file_write_seconds']=save_time['wall_seconds'];record['ssd_file_bytes']=path.stat().st_size
    def quantize():
        result={}
        for i,(conv,state) in current.cache.items():
            scale=state.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
            result[i]=(conv.cpu(),(state/scale).round().clamp(-127,127).to(torch.int8).cpu(),scale.cpu())
        return result
    quant,encode_time=measure(quantize)
    record['quantize_and_offload_seconds']=encode_time['wall_seconds']
    record['quantized_host_bytes']=sum(t.numel()*t.element_size() for v in quant.values() for t in v)
    def from_quant():
        return restored({i:(conv.cuda(),q.cuda().float()*scale.cuda()) for i,(conv,q,scale) in quant.items()})
    def recompute():
        s=PackedSession(ids.shape[1],full);s.feed(model,ids[:,:n+g]);return s
    def sparse():
        s=Session(ids.shape[1],full);s.params.seqlen_offset=n
        s.params.key_value_memory_dict={i:tuple(t.clone() for t in pair) for i,pair in initial.cache.items()}
        feed_block(model,s,ids[:,n:n+g],last_only=True);return s
    methods={'gpu_resident_copy':current.branch,'cpu_offload':lambda:restored(cpu),
             'ssd_load':lambda:restored(torch.load(path,weights_only=True)),
             'int8_state':from_quant,'tokens_only':recompute,'sparse_checkpoint':sparse}
    for name,fn in methods.items():
        guard.check();fn() # excluded warmup
        samples=[]
        for repeat in range(cfg['storage_repeats']):
            gc.collect();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
            s,elapsed=measure(fn)
            samples.append({**elapsed,'peak_extra_bytes':torch.cuda.max_memory_allocated()-base})
            if repeat==0:
                pred=decode(s)
                target=ids[0,n+g+1:n+g+w+1]
                delta=float(torch.nn.functional.cross_entropy(pred,target)-torch.nn.functional.cross_entropy(reference,target))
                if name!='int8_state':assert_close(pred,reference,TOL)
                delta8=float(torch.nn.functional.cross_entropy(pred[:8],target[:8])-torch.nn.functional.cross_entropy(reference[:8],target[:8]))
                record['methods'][name]={'post_delta_nll':delta,'post_delta_nll_w8':delta8,
                                         'max_logits_error':float((pred-reference).abs().max())}
            del s
        record['methods'][name]['timing']=samples
        write(out/'measurements.json',record)
        print(args.model,name,flush=True)
    # Test dependency coherence by reusing a valid full checkpoint from a wrong token prefix.
    negative=current.branch();negative.cache[0][1].zero_()
    try:assert_close(decode(negative),reference,TOL)
    except AssertionError:record['wrong_state_control']='detected'
    else:raise AssertionError('corruption undetected')
    write(out/'measurements.json',record)
    write(out/'summary.json',{'status':'PASS','model':args.model,'methods':len(methods),
          'scope':'16 duplicate-history sessions are a controlled tensor residency test, not serving throughput.'})
    seal(out)


if __name__=='__main__':main()
