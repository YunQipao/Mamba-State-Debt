"""Measure the equal-optimization full-width control on the two auxiliary requests."""
import argparse

import torch

from analyze_phase3a import verify_seal
from phase3a_dynamic import make_plan
from phase3a_run import Guard
from phase3b0r_bench import latency_visit, split
from phase3b0r_gate import load, read, setup
from phase3b0r_packed import pack_model
from review_provenance import ROOT, capture, seal, write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--model',required=True)
    parser.add_argument('--formal',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    formal=ROOT/args.formal
    verify_seal(formal)
    assert read(formal/'summary.json')['model']==args.model
    cfg=read(ROOT/args.config)
    setup(cfg,args.model)
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=False)
    write(out/'provenance.json',capture({**cfg,**vars(args)},[args.config,cfg['data'],args.formal+'/seal.json',
            'PHASE3B0R_PROTOCOL.md','docs/phase3b0r/additional-control-protocol.md'],models=[args.model]))
    model,_,rows=load(cfg,args.model)
    full=make_plan(model)
    pack_model(model,{})
    guard=Guard()
    records=[]
    for case in cfg['cases'][1:]:
        suite=rows[:cfg['requests']]
        inputs=[split(torch.tensor(r['tokens'],device='cuda')[None],cfg['prefix'],case['gap'],cfg['post']) for r in suite]
        guard.check()
        warm=latency_visit(model,full,full,inputs[-1],'packed_full')
        for i,(doc,segments) in enumerate(zip(suite,inputs)):
            guard.check()
            records.append({'case':case['name'],'row':i,'input_sha256':doc['input_sha256'],
                            **latency_visit(model,full,full,segments,'packed_full')})
            write(out/'timings.json',records)
        print(case['name'],'first warmup',warm['wall'],'completed',len(suite),flush=True)
    write(out/'summary.json',{'status':'PASS','model':args.model,'strategy':'packed_full','rows':len(records)})
    seal(out)


if __name__=='__main__':
    main()
