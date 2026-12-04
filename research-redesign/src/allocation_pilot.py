"""Small causal pilots with one live partitioned state and no historical checkpoint."""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phase3a_dynamic import Session,make_plan,state_bytes
from phase3a_run import Guard,allocation
from phase3b0_run import CAL,TOL,measure
sys.path.insert(0,str(ROOT/'scripts'))
from phase3b0r_gate import setup,load
from phase3b0r_packed import PackedSession,pack_model,narrow_cache,widen_cache
from review_provenance import capture,write,seal
from runtime import assert_close


def read(p):
    return json.loads(p.read_text())


def scored(logits, targets):
    return torch.nn.functional.cross_entropy(logits,targets,reduction='none').double().cpu().tolist()


def decode(model,session,tokens):
    return torch.stack([session.feed(model,t)[0,0] for t in tokens.split(1,dim=1)])


def partition(model,session):
    compact=narrow_cache(model,session)
    dormant={}
    for i,layer in enumerate(model.backbone.layers):
        tier=layer.mixer.packed
        conv,ssm=session.cache[i]
        cc=torch.tensor(sorted(set(range(conv.shape[1]))-set(tier.conv_ids.tolist())),device='cuda',dtype=torch.long)
        hh=torch.tensor(sorted(set(range(ssm.shape[1]))-set(tier.head_ids.tolist())),device='cuda',dtype=torch.long)
        dormant[i]=(cc,hh,conv.index_select(1,cc),ssm.index_select(1,hh))
    session.cache.clear()
    return compact,dormant


def merge(model,compact,dormant,full):
    session=Session(compact.capacity,full)
    session.params.seqlen_offset=compact.offset
    for i,layer in enumerate(model.backbone.layers):
        m=layer.mixer
        cv,ss=m.allocate_inference_cache(1,compact.capacity)
        cc,hh,conv,ssm=dormant[i]
        cv.index_copy_(1,cc,conv);ss.index_copy_(1,hh,ssm)
        cv.index_copy_(1,m.packed.conv_ids,compact.cache[i][0]);ss.index_copy_(1,m.packed.head_ids,compact.cache[i][1])
        session.cache[i]=(cv,ss)
    return session


def choices(model,order,cfg,features):
    layers=len(model.backbone.layers);heads=model.backbone.layers[0].mixer.nheads
    keep=round(heads*(cfg['allocation_fraction'] if heads==24 else cfg['allocation_fraction_370m']))
    budget=(heads-keep)*layers
    def selected(indices):
        remaining={i:heads for i in range(layers)}
        for j in range(budget):remaining[indices[j%len(indices)]]-=1
        return {i:sorted(order[i][:n]) for i,n in remaining.items()}
    result={'uniform':{i:list(range(keep)) for i in range(layers)},
            'gradient':{i:sorted(order[i][:keep]) for i in range(layers)}}
    result['anchor']=allocation(model,{'scope':'all','mask':'anchor','fraction':keep/heads},order,0)[1]
    for name,start in (('early',0),('middle',layers//3),('late',2*layers//3)):
        result[name]=selected(list(range(start,start+layers//3)))
    result['prefix_proxy']=selected(sorted(range(layers),key=lambda i:features[i])[:layers//3])
    assert all(sum(heads-len(v) for v in s.values())==budget for s in result.values())
    return result,budget


def errors(model,a,f,selection):
    stats={}
    for i,(conv,ssm) in a.cache.items():
        native=f.cache[i]
        h=selection[i]; inactive=sorted(set(range(ssm.shape[1]))-set(h))
        def rel(x,y):return float((x.double()-y.double()).norm()/y.double().norm().clamp_min(1e-12))
        stats[str(i)]={'active':rel(ssm[:,h],native[1][:,h]),
                       'paused':rel(ssm[:,inactive],native[1][:,inactive]) if inactive else None,
                       'conv':rel(conv,native[0])}
    return stats


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();cfg=read(ROOT/args.config);setup(cfg,args.model)
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=False)
    write(out/'provenance.json',capture({**cfg,**vars(args)},[args.config,cfg['data'],CAL[args.model],
          'research-redesign/PROTOCOL.md',str(Path(__file__).relative_to(ROOT))],models=[args.model]))
    model,order,rows=load(cfg,args.model);full=make_plan(model);guard=Guard();records=[]
    for idx,row in enumerate(rows[cfg['offset']:cfg['offset']+cfg['documents']]):
        guard.check();tokens=torch.tensor(row['tokens'],device='cuda')[None]
        n,g,w=cfg['prefix'],cfg['gap'],cfg['post'];gap=tokens[:,n:n+g];post=tokens[:,n+g:n+g+w]
        pack_model(model,{})
        feature={}
        hooks=[layer.mixer.register_forward_hook(lambda mod,inp,out,i=i:feature.update({i:float(out.detach().float().square().mean())}))
               for i,layer in enumerate(model.backbone.layers)]
        initial=PackedSession(tokens.shape[1],full);initial.feed(model,tokens[:,:n])
        for hook in hooks:hook.remove()
        reference=initial.branch()
        f_gap,f_time=measure(lambda:decode(model,reference,gap))
        f_end=reference.branch();f_post=decode(model,reference,post)
        policies,budget=choices(model,order,cfg,feature)
        for name,selection in policies.items():
            guard.check()
            _,packing=measure(lambda:pack_model(model,selection))
            current=initial.branch()
            (current,dormant),split_time=measure(lambda:partition(model,current))
            active_bytes=state_bytes(current)
            dormant_bytes=sum(t.numel()*t.element_size() for v in dormant.values() for t in v)
            y,timing=measure(lambda:decode(model,current,gap))
            active_full=initial.branch() if idx==0 and name=='gradient' else None
            if active_full is not None:
                # Prior accepted implementation serves as an independent layout contract.
                control=narrow_cache(model,active_full)
                assert_close(decode(model,control,gap),y,TOL)
                prior=widen_cache(model,active_full,control)
            actual,join_time=measure(lambda:merge(model,current,dormant,full))
            if active_full is not None:
                for i in actual.cache:
                    for x,z in zip(actual.cache[i],prior.cache[i]):assert_close(x,z,TOL)
            stats=errors(model,actual,f_end,selection)
            outputs={'natural':decode(model,actual.branch(),post)}
            if name in ('gradient','late'):
                for which in ('active','paused'):
                    swap=actual.branch()
                    for i in swap.cache:
                        m=model.backbone.layers[i].mixer;heads=selection[i]
                        if which=='paused':heads=sorted(set(range(m.nheads))-set(heads))
                        ids=torch.tensor(heads,device='cuda',dtype=torch.long)
                        channels=torch.tensor([c for h in heads for c in range(h*m.headdim,(h+1)*m.headdim)],device='cuda',dtype=torch.long)
                        swap.cache[i][1].index_copy_(1,ids,f_end.cache[i][1].index_select(1,ids))
                        swap.cache[i][0].index_copy_(1,channels,f_end.cache[i][0].index_select(1,channels))
                    outputs['full_'+which+'_oracle']=decode(model,swap,post)
            records.append({'id':row['id'],'input_sha256':row['input_sha256'],'row':idx,'policy':name,
                  'split':'discovery' if idx<cfg['discovery_documents'] else 'internal_holdout',
                  'head_tokens_removed':budget*g,'selection':selection,'prefix_features':feature,
                  'gap_nll':scored(y,tokens[0,n+1:n+g+1]),'full_gap_nll':scored(f_gap,tokens[0,n+1:n+g+1]),
                  'full_post_nll':scored(f_post,tokens[0,n+g+1:n+g+w+1]),
                  'post_nll':{k:scored(v,tokens[0,n+g+1:n+g+w+1]) for k,v in outputs.items()},
                  'geometry':stats,'gap_seconds':timing['wall_seconds'],'full_gap_seconds':f_time['wall_seconds'],
                  'pack_seconds':packing['wall_seconds'],'split_seconds':split_time['wall_seconds'],'join_seconds':join_time['wall_seconds'],
                  'active_bytes':active_bytes,'dormant_bytes_including_maps':dormant_bytes,
                  'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
            write(out/'rows.json',records)
            del actual,current,dormant
        print(args.model,idx+1,cfg['documents'],flush=True);gc.collect()
    write(out/'summary.json',{'status':'PASS','model':args.model,'rows':len(records),'documents':cfg['documents'],
          'scope':'Exploratory teacher forcing, reference and Oracle paths excluded from deployable-state ledger and timing.'})
    seal(out)


if __name__=='__main__':main()
