"""CUDA acceptance and negative controls before timing packed Mamba2."""
import argparse
import json
import os

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.modules.mamba2 import Mamba2

from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from mamba2_permutation_utils import make_head_index, permute_mamba2_heads_
from phase3a_dynamic import Session, make_plan
from phase3a_run import Guard, allocation
from phase3b0_block import feed_block
from phase3b0_run import CAL, TOL
from phase3b0r_packed import PackedMixer, PackedSession, attach, narrow_cache, pack_model, widen_cache
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, write
from runtime import assert_close
from scan_precision import enable


def read(path):
    return json.loads(path.read_text())


def setup(cfg, model_name):
    assert os.environ['TRITON_F32_DEFAULT'] == 'ieee'
    assert os.environ['STATE_DEBT_SCAN_PRECISION'] == 'fp64_cumsum'
    torch.manual_seed(cfg['seed'])
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    torch.empty(1, device='cuda')
    torch.cuda.synchronize()
    exclusivity()


def load(cfg, model_name):
    model = MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/model_name),device='cuda',dtype=torch.float32).eval()
    attach(model)
    order = read(ROOT/CAL[model_name])['orders']
    rows = [json.loads(line) for line in (ROOT/cfg['data']).read_text().splitlines()]
    return model,order,rows


def width_plan(model, order, fraction):
    return allocation(model, {'scope':'all','mask':'gradient','fraction':fraction}, order, 0)


def step_sequence(session, model, ids):
    return torch.cat([session.feed(model,one)[0] for one in ids.split(1, dim=1)])


def native_prefix(model, ids, capacity, plan):
    result = Session(capacity, plan)
    logits = result.feed(model,ids)[0]
    return result,logits


def dense_cache_metrics(a, b):
    return {str(i):[assert_close(x,y,TOL) for x,y in zip(a.cache[i], b.cache[i])] for i in a.cache}


def packed_cache_metrics(model, packed, dense, selection, keep):
    metrics = {}
    for i, layer in enumerate(model.backbone.layers):
        m = layer.mixer
        chosen = list(selection.get(i, range(m.nheads)))
        conv_heads = chosen + [h for h in range(m.nheads) if h not in chosen] if keep else chosen
        conv_index = [j for h in conv_heads for j in range(h*m.headdim,(h+1)*m.headdim)]
        conv_index += list(range(m.d_ssm,m.d_ssm+2*m.ngroups*m.d_state))
        conv,state = dense.cache[i]
        given = packed.cache[i]
        metrics[str(i)] = [assert_close(given[0], conv[:,conv_index],TOL),
                           assert_close(given[1],state[:,chosen],TOL)]
    return metrics


def static_check(model, selection, logical, full, prefix, post, capacity):
    dense, reference = native_prefix(model,prefix,capacity,logical)
    actual = PackedSession(capacity,full)
    current = actual.feed(model,prefix)[0]
    prefix_cache = packed_cache_metrics(model,actual,dense,selection,False)
    gap = assert_close(step_sequence(actual,model,post),step_sequence(dense,model,post),TOL)
    both = packed_cache_metrics(model,actual,dense,selection,False)
    branch = actual.branch()
    old = actual.cache[0][1].clone()
    branch.cache[0][1].zero_()
    assert torch.equal(actual.cache[0][1],old) and branch.offset == actual.offset
    actual.reset()
    assert actual.offset == 0 and not actual.cache
    assert_close(actual.feed(model,prefix)[0],current,TOL)
    return {'prefill':assert_close(current,reference,TOL),'prefix_cache':prefix_cache,'steps':gap,
            'cache':both,'branch_reset':'pass'}


def dynamic_check(model, selection, logical, full, initial, gap, post, keep):
    pack_model(model,selection,keep)
    dense = initial.branch()
    dense.select(logical)
    packed = narrow_cache(model,initial)
    start_cache = packed_cache_metrics(model,packed,initial,selection,keep)
    got, want = step_sequence(packed,model,gap),step_sequence(dense,model,gap)
    parity = {'start_cache':start_cache,'gap':assert_close(got,want,TOL),
              'gap_cache':packed_cache_metrics(model,packed,dense,selection,keep)}
    if not keep:
        for i, layer in enumerate(model.backbone.layers):
            ids = make_head_index(logical[i].inactive,layer.mixer.headdim)
            dense.cache[i][0].index_copy_(1,ids,initial.cache[i][0].index_select(1,ids))
    actual = widen_cache(model,initial.branch(),packed)
    dense.select(full)
    parity['restored_layout'] = dense_cache_metrics(actual,dense)
    parity['natural_post'] = assert_close(step_sequence(actual,model,post),step_sequence(dense,model,post),TOL)
    return parity


def recovery_check(model, full, initial, gap, post):
    exact, serial = initial.branch(),initial.branch()
    feed_block(model,exact,gap,last_only=True)
    step_sequence(serial,model,gap)
    caches = dense_cache_metrics(exact,serial)
    false_history = serial.branch()
    false_history.cache[0][0].zero_()
    wrong_heads = serial.branch()
    wrong_heads.cache[0][1].copy_(serial.cache[0][1].roll(1,dims=1))
    negatives = {}
    for name, control in (('omitted_conv',false_history),('wrong_heads',wrong_heads)):
        try:
            dense_cache_metrics(control,serial)
        except AssertionError:
            negatives[name]='detected'
        else:
            raise AssertionError(f'Undetected negative {name}')
    return {'cache':caches,'post':assert_close(step_sequence(exact,model,post),
                                               step_sequence(serial,model,post),TOL),'negative':negatives}


def permutation_check(model, full, selection, prefix, steps, capacity):
    def transform(mixer, perm):
        permute_mamba2_heads_(mixer,perm)

    original, boundary = native_prefix(model,prefix,capacity,full)
    outputs = step_sequence(original,model,steps)
    orders = []
    for i,layer in enumerate(model.backbone.layers):
        m = layer.mixer
        if m.ngroups != 1:
            raise ValueError('Inherited full permutation check uses shared B/C')
        heads = selection[i]
        reorder = torch.tensor(heads+[h for h in range(m.nheads) if h not in heads],device='cuda')
        orders.append(reorder)
        transform(m,reorder)
    try:
        changed, result = native_prefix(model,prefix,capacity,full)
        matches = assert_close(step_sequence(changed,model,steps),outputs,TOL)
        comparison = {}
        for i, (layer,reorder) in enumerate(zip(model.backbone.layers,orders)):
            m = layer.mixer
            feature = make_head_index(reorder,m.headdim)
            channels = torch.cat((feature,torch.arange(m.d_ssm,m.d_ssm+2*m.d_state,device='cuda')))
            conv,state=original.cache[i]
            comparison[str(i)]=[assert_close(changed.cache[i][0],conv.index_select(1,channels),TOL),
                                assert_close(changed.cache[i][1],state.index_select(1,reorder),TOL)]
    finally:
        for layer,reorder in zip(model.backbone.layers,orders):
            transform(layer.mixer,reorder.argsort())
    return {'prefix':assert_close(result,boundary,TOL),'continuation':matches,'cache':comparison}


def grouped_check():
    native = Mamba2(64,d_state=32,headdim=16,ngroups=2,layer_idx=0,device='cuda',dtype=torch.float32).eval()
    logical = ElasticMamba2HeadBlock(native)
    selection = (0,2,3,4,5,7)
    active = torch.tensor(selection,device='cuda')
    x = torch.randn(1,5,64,device='cuda')
    conv,state = logical.allocate_inference_cache(1,5)
    packed = PackedMixer(logical,selection,False)
    buffers = packed.allocate(x)
    pairs = []
    for token in x.split(1,dim=1):
        pairs.append(assert_close(packed.step(token,*buffers),logical.step(token,conv,state,active),TOL))
    return {'logits':pairs,'state':assert_close(buffers[1],state.index_select(1,active),TOL),
            'conv':assert_close(buffers[0],conv.index_select(1,packed.conv_ids),TOL)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    args=p.parse_args()
    cfg=read(ROOT/args.config)
    setup(cfg,args.model)
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=False)
    write(out/'provenance.json',capture({**cfg,**vars(args)},[args.config,cfg['data'],CAL[args.model]],models=[args.model]))
    model,order,rows=load(cfg,args.model)
    row=rows[0]
    ids=torch.tensor(row['tokens'],device='cuda')[None]
    prefix=ids[:,:cfg['prefix']]; g=cfg['gate_gap']; end=cfg['prefix']+g
    gap,post=ids[:,cfg['prefix']:end],ids[:,end:end+cfg['post']]
    full=make_plan(model); cap=ids.shape[1]
    initial,_=native_prefix(model,prefix,cap,full)
    guard=Guard()
    pack_model(model,{})
    checks={'input_sha256':row['input_sha256'],'100_percent':static_check(model,{},full,full,prefix,post,cap),
            'grouped_cuda':grouped_check()}
    write(out/'validation.json',checks)
    for case in cfg['cases']:
        guard.check()
        plan,selection=width_plan(model,order,case['fraction'])
        pack_model(model,selection)
        checks[case['name']]={'static':static_check(model,selection,plan,full,prefix,post,cap),
                              'compact_dynamic':dynamic_check(model,selection,plan,full,initial,gap,post,False),
                              'history_preserving':dynamic_check(model,selection,plan,full,initial,gap,post,True)}
        write(out/'validation.json',checks)
    checks['physical_permutation']=permutation_check(model,full,width_plan(model,order,.83)[1],prefix,post,cap)
    real_gap=cfg['cases'][0]['gap']
    boundary=cfg['prefix']+real_gap
    checks['full_gap_scan']=recovery_check(model,full,initial,ids[:,cfg['prefix']:boundary],ids[:,boundary:boundary+cfg['post']])
    write(out/'validation.json',checks)
    write(out/'summary.json',{'status':'PASS','model':args.model,'checks':list(checks)[1:]})
    seal(out)
    print(args.model,'CUDA acceptance passed',flush=True)


if __name__=='__main__':
    main()
