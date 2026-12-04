"""Small greedy histories and same-token recovery controls, with no task-quality claims."""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from phase3a_dynamic import Session,make_plan
from phase3a_run import Guard
from phase3b0r_gate import setup,load,width_plan
from phase3b0r_packed import PackedMixer,pack_model,narrow_cache,widen_cache
from phase3b0_run import CAL,TOL
from review_provenance import capture,write,seal
from runtime import assert_close
from suffix import scanner


def greedy(model,session,first,count):
    tokens=[];logits=first
    for _ in range(count):
        token=logits[:,-1].argmax(-1)[:,None]
        tokens.append(token.item())
        logits=session.feed(model,token)
    return tokens,logits


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'research/phase3c/config.json').read_text());setup(cfg,a.model)
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
    recall='results/phase3b0/data-v2/recall-discovery.jsonl'
    write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3c/config.json','research/phase3c/PROTOCOL.md',
          str(Path(__file__).relative_to(ROOT)),'research/phase3c/suffix.py',cfg['data'],recall,CAL[a.model]],models=[a.model,'gpt-neox-20b']))
    model,orders,docs=load(cfg,a.model);pack_model(model,{})
    full=make_plan(model);_,selection=width_plan(model,orders,.83)
    tiers={i:PackedMixer(l.mixer,range(l.mixer.nheads),False) for i,l in enumerate(model.backbone.layers)}
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
    guard=Guard();result=[]
    for row in docs[:cfg['generation_documents']]:
        guard.check();ids=torch.tensor(row['tokens'][:cfg['prefix']],device='cuda')[None]
        initial=Session(2000,full);first=initial.feed(model,ids)
        full_path=initial.branch()
        full_ids,_=greedy(model,full_path,first,cfg['generation_gap']+cfg['generation_post'])
        pack_model(model,selection)
        actual=narrow_cache(model,initial)
        narrow_ids,narrow_last=greedy(model,actual,first,cfg['generation_gap'])
        sequence=torch.tensor(narrow_ids,device='cuda')[None]
        reference=initial.branch()
        for token in sequence.split(1,dim=1):
            native_last=reference.feed(model,token)
        exact=initial.branch()
        with scanner(model,tiers):
            restored=model(sequence,inference_params=exact.params,num_last_tokens=1).logits
        exact.params.seqlen_offset+=sequence.shape[1]
        checks={'next_logits':assert_close(restored,native_last,TOL),
                'cache':[assert_close(t,reference.cache[i][k],TOL) for i,v in exact.cache.items() for k,t in enumerate(v)]}
        natural=widen_cache(model,initial.branch(),actual)
        # To score the next token after the boundary, consume the same next token in both restored paths.
        next_token=native_last[:,-1].argmax(-1)[:,None]
        exact_next=exact.feed(model,next_token)
        natural_next=natural.feed(model,next_token)
        exact_ids,_=greedy(model,exact,exact_next,cfg['generation_post']-1)
        natural_ids,_=greedy(model,natural,natural_next,cfg['generation_post']-1)
        exact_suffix=[next_token.item(),*exact_ids]
        natural_suffix=[next_token.item(),*natural_ids]
        result.append({'id':row['id'],'input_sha256':row['input_sha256'],'full_generated':full_ids,
              'narrow_history':narrow_ids,'exact_generated_after_shared_next':exact_suffix,
              'natural_generated_after_shared_next':natural_suffix,'checks':checks,
              'gap_token_agreement':sum(x==y for x,y in zip(narrow_ids,full_ids))/len(narrow_ids),
              'full_trajectory_suffix_agreement':sum(x==y for x,y in zip(exact_suffix,full_ids[len(narrow_ids):]))/len(exact_suffix),
              'natural_vs_exact_suffix_agreement':sum(x==y for x,y in zip(exact_suffix,natural_suffix))/len(exact_suffix),
              'text':{name:tokenizer.decode(value) for name,value in (('full',full_ids),('narrow',narrow_ids),('restored',exact_suffix),('natural',natural_suffix))}})
        write(out/'generation.json',result)
    answers=[]
    for row in [json.loads(l) for l in (ROOT/recall).read_text().splitlines()][:16]:
        guard.check();ids=torch.tensor(row['tokens'],device='cuda')[None]
        initial=Session(ids.shape[1]+4,full);initial.feed(model,ids[:,:512])
        reference=initial.branch()
        for token in ids[:,512:].split(1,dim=1):
            full_logits=reference.feed(model,token)
        actual=narrow_cache(model,initial)
        for token in ids[:,512:640].split(1,dim=1):
            actual.feed(model,token)
        natural=widen_cache(model,initial.branch(),actual)
        for token in ids[:,640:].split(1,dim=1):
            narrow_logits=natural.feed(model,token)
        values={}
        for name,logits in (('full',full_logits),('natural',narrow_logits)):
            values[name]={'greedy_token':int(logits[0,-1].argmax()),'greedy_correct':bool(logits[0,-1].argmax()==row['target_token']),
                          'four_choice_correct':bool(row['label_ids'][int(logits[0,-1,row['label_ids']].argmax())]==row['target_token'])}
        answers.append({'id':row['id'],'family_id':row['family_id'],'target_token':row['target_token'],'strategies':values})
    write(out/'recall.json',answers)
    write(out/'summary.json',{'status':'PASS','model':a.model,'generation_documents':len(result),'recall_variants':len(answers),
          'scope':'Greedy history-divergence and first-answer diagnostic on previously seen discovery inputs.'})
    seal(out)


if __name__=='__main__':main()
