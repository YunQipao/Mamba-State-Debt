"""Exact suffix scan with its actual two-stream block boundary and clean checkpoint."""
import argparse
import contextlib
import json
import sys
import types
from pathlib import Path

import torch
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from phase3a_dynamic import Session,make_plan,state_bytes
from phase3b0r_gate import setup,load
from phase3b0_run import CAL,TOL,measure
from phase3a_run import Guard
from phase3b0_block import local_scan
from phase3b0r_packed import PackedMixer,PackedSession,pack_model,narrow_cache,widen_cache
from review_provenance import capture,write,seal
from runtime import assert_close


def scan(tier,hidden,conv,state):
    z,raw,dt=tier._project(hidden)
    history=torch.cat((conv,raw.transpose(1,2)),dim=-1).contiguous()
    values=causal_conv1d_fn(history,tier.conv_weight,tier.conv_bias,activation=tier.activation)[...,tier.d_conv:].transpose(1,2)
    conv.copy_(history[...,-tier.d_conv:])
    x,b,c=tier._split_conv(values)
    y,final=mamba_chunk_scan_combined(x.contiguous(),dt.contiguous(),tier.A,b.contiguous(),c.contiguous(),
          chunk_size=256,D=tier.D,dt_bias=tier.dt_bias,dt_softplus=True,
          initial_states=state.contiguous(),return_final_states=True)
    state.copy_(final)
    return tier._readout(y.flatten(-2),z)


@contextlib.contextmanager
def scanner(model,tiers):
    originals={}
    for i,tier in tiers.items():
        mixer=model.backbone.layers[i].mixer
        originals[i]=mixer.forward
        def forward(self,hidden,*,inference_params,local_tier=tier,**kwargs):
            return scan(local_tier,hidden,*inference_params.key_value_memory_dict[self.layer_idx])
        mixer.forward=types.MethodType(forward,mixer)
    try:
        yield
    finally:
        for i,fn in originals.items():
            model.backbone.layers[i].mixer.forward=fn


def decode(model,session,ids):
    return torch.cat([session.feed(model,t)[0] for t in ids.split(1,dim=1)])


def cached_clone(source,indices,full):
    s=Session(source.capacity,full);s.params.seqlen_offset=source.offset
    s.params.key_value_memory_dict={i:tuple(t.clone() for t in source.cache[i]) for i in indices}
    return s


def suffix_recompute(model,initial,boundary,tiers):
    session=cached_clone(initial,tiers,initial.plan)
    hidden=torch.cat([b[0] for b in boundary],dim=1)
    residual=torch.cat([b[1] for b in boundary],dim=1)
    with scanner(model,tiers):
        for i in tiers:
            hidden,residual=model.backbone.layers[i](hidden,residual,inference_params=session.params)
    return session


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'research/phase3c/config.json').read_text());setup(cfg,a.model)
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
    write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3c/config.json','research/phase3c/PROTOCOL.md',
          str(Path(__file__).relative_to(ROOT)),cfg['data'],CAL[a.model]],models=[a.model]))
    model,orders,rows=load(cfg,a.model);pack_model(model,{})
    full=make_plan(model);depth=len(model.backbone.layers);cut=round(depth*cfg['suffix_cut_fraction'])
    tiers={i:PackedMixer(layer.mixer,range(layer.mixer.nheads),False) for i,layer in enumerate(model.backbone.layers)}
    selection={i:sorted(orders[i][:round(model.backbone.layers[i].mixer.nheads*cfg['suffix_head_keep_fraction'])])
               for i in range(cut,depth)}
    guard=Guard();records=[]
    for j,row in enumerate(rows[:cfg['suffix_documents']]):
        guard.check();ids=torch.tensor(row['tokens'],device='cuda')[None]
        n,g,w=cfg['prefix'],cfg['gap'],cfg['post'];gap=ids[:,n:n+g];post=ids[:,n+g:n+g+w]
        pack_model(model,{})
        initial=Session(ids.shape[1],full);initial.feed(model,ids[:,:n])
        reference=initial.branch();decode(model,reference,gap)
        end=reference.branch();full_logits=decode(model,reference,post)
        pack_model(model,selection)
        actual=narrow_cache(model,initial)
        boundary=[]
        def save_boundary(module,args,kwargs):
            h=args[0];r=args[1] if len(args)>1 else kwargs['residual']
            boundary.append((h.detach().clone(),r.detach().clone()))
        hook=model.backbone.layers[cut].register_forward_pre_hook(save_boundary,with_kwargs=True)
        trace=actual.record()
        _,narrow_time=measure(lambda:decode(model,actual,gap))
        hook.remove();actual.trace=None
        joined=widen_cache(model,initial.branch(),actual)
        local,local_time=measure(lambda:local_scan(model,initial,actual,trace,full))
        tail_tiers={i:tiers[i] for i in range(cut,depth)}
        suffix,restore_time=measure(lambda:suffix_recompute(model,initial,boundary,tail_tiers))
        recovered=joined.branch()
        for i in tail_tiers:
            recovered.cache[i]=tuple(t.clone() for t in suffix.cache[i])
        checks={str(i):[assert_close(t,end.cache[i][k],TOL) for k,t in enumerate(v)] for i,v in recovered.cache.items()}
        def whole():
            s=initial.branch()
            with scanner(model,tiers):
                model(gap,inference_params=s.params,num_last_tokens=1)
            s.params.seqlen_offset+=g
            return s
        whole_state,whole_time=measure(whole)
        quality={}
        for name,s in (('natural',joined),('local',local),('suffix_exact',recovered),('full_gap',whole_state)):
            logits=decode(model,s,post)
            if name in ('suffix_exact','full_gap'):
                assert_close(logits,full_logits,TOL)
            target=ids[0,n+g+1:n+g+w+1]
            scores=torch.nn.functional.cross_entropy(logits,target,reduction='none')
            base=torch.nn.functional.cross_entropy(full_logits,target,reduction='none')
            quality[name]={'delta_w8':float((scores-base)[:8].mean()),'delta_w32':float((scores-base).mean())}
        # Cost-only execution excludes the diagnostic per-layer traces and the Full reference.
        boundary_cost=[]
        def record(module,args,kwargs):
            boundary_cost.append((args[0].detach().clone(),args[1].detach().clone()))
        clean=narrow_cache(model,initial)
        h=model.backbone.layers[cut].register_forward_pre_hook(record,with_kwargs=True)
        _,recorded_gap=measure(lambda:decode(model,clean,gap));h.remove()
        clean_without=narrow_cache(model,initial)
        _,unrecorded_gap=measure(lambda:decode(model,clean_without,gap))
        repeated=[]
        for _ in range(3):
            _,st=measure(lambda:suffix_recompute(model,initial,boundary_cost,tail_tiers))
            _,ft=measure(whole)
            repeated.append({'suffix':st,'full_gap':ft})
        tail_bytes=sum(t.numel()*t.element_size() for i in tail_tiers for t in initial.cache[i])
        records.append({'id':row['id'],'input_sha256':row['input_sha256'],'cut':cut,'depth':depth,
                        'checks':checks,'quality':quality,'suffix_seconds':restore_time,'full_seconds':whole_time,
                        'local_seconds':local_time,'timing_repeats':repeated,
                        'boundary_bytes':sum(t.numel()*t.element_size() for b in boundary_cost for t in b),
                        'suffix_checkpoint_bytes':tail_bytes,'recorded_gap':recorded_gap,'unrecorded_gap':unrecorded_gap,
                        'full_checkpoint_bytes':state_bytes(initial),'active_cache_bytes':state_bytes(actual)})
        write(out/'rows.json',records);print(a.model,'suffix',j+1,flush=True)
    write(out/'summary.json',{'status':'PASS','model':a.model,'documents':len(records),'exact':True})
    seal(out)


if __name__=='__main__':main()
