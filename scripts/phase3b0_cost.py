"""Synchronized batch-one timings for full requests and cache recovery primitives."""
import argparse
import gc
import json
import os
import statistics
import time

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from phase3a_dynamic import Session, make_plan, replay_local, state_bytes
from phase3a_run import Guard, allocation
from phase3b0_block import attach, clone_cache, feed_block, local_scan
from phase3b0_run import CAL, measure, read
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, sha, write
from scan_precision import enable


def token_loop(session, model, segment, guard):
    for part in segment.split(1, dim=1):
        guard.check()
        session.feed(model, part)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gaps", type=int, nargs="+", default=[32,128,512])
    args = parser.parse_args()
    assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
    assert os.environ["STATE_DEBT_SCAN_PRECISION"] == "fp64_cumsum"
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    exclusivity()
    out = ROOT/args.output
    out.mkdir(parents=True, exist_ok=False)
    guard = Guard()
    cal = CAL[args.model]
    input_gate = "results/phase3a/a0-v1"
    assert read(ROOT/input_gate/"summary.json")["passed"]==20
    write(out/"provenance.json",capture({**vars(args),"warmups":1,"repeats":3,"post":8},
          [args.data,cal,input_gate+"/seal.json"],models=[args.model]))
    orders = read(ROOT/cal)["orders"]
    row = json.loads((ROOT/args.data).read_text().splitlines()[0])
    ids = torch.tensor(row["tokens"], device="cuda")[None]
    model = MambaLMHeadModel.from_pretrained(str(ROOT/"assets/models"/args.model), device="cuda", dtype=torch.float32).eval()
    attach(model)
    full = make_plan(model)
    gradient, sel = allocation(model,{"scope":"all","mask":"gradient","fraction":.83},orders,0)
    contiguous = make_plan(model,{i:list(range(len(v))) for i,v in sel.items()})
    results = []
    for gap in args.gaps:
        prefix, segment, post = ids[:, :512], ids[:, 512:512+gap], ids[:, 512+gap:520+gap]
        assert segment.shape[1]==gap and post.shape[1]==8
        strategies = ("full","freeze","contiguous","freeze_log","local_token","local_chunk","full_gap_chunk","partial_full_suffix32")
        if gap == 512:
            strategies = tuple(x for x in strategies if x not in {"contiguous","freeze_log","local_token"})
        for strategy in strategies:
            visits=[]
            for attempt in range(4):
                guard.check()
                gc.collect()
                torch.cuda.reset_peak_memory_stats()
                before = time.perf_counter()
                phases={}
                base=Session(512+gap+8,full)
                _,phases["prefill"]=measure(lambda:base.feed(model,prefix))
                if strategy in {"local_token","local_chunk","full_gap_chunk","partial_full_suffix32"}:
                    a,phases["checkpoint_copy"]=measure(base.branch)
                else:
                    a=base
                narrow = strategy!="full"
                width=contiguous if strategy=="contiguous" else gradient
                if narrow:
                    _,phases["switch_narrow"]=measure(lambda:a.select(width))
                if strategy in {"freeze_log","local_token","local_chunk"}:
                    traces=a.record()
                if strategy=="partial_full_suffix32" and gap>32:
                    _,p1=measure(lambda:token_loop(a,model,segment[:, :-32],guard))
                    polluted,phases["suffix_checkpoint_copy"]=measure(a.branch)
                    _,p2=measure(lambda:token_loop(a,model,segment[:, -32:],guard))
                    phases["gap"]={k:p1[k]+p2[k] for k in p1}
                else:
                    polluted=base
                    _,phases["gap"]=measure(lambda:token_loop(a,model,segment,guard))
                a.trace=None
                if strategy=="local_token":
                    a,phases["recovery"]=measure(lambda:replay_local(model,base,traces))
                elif strategy=="local_chunk":
                    a,phases["recovery"]=measure(lambda:local_scan(model,base,a,traces,full))
                elif strategy in {"full_gap_chunk","partial_full_suffix32"}:
                    source=base if strategy=="full_gap_chunk" else polluted
                    replay_ids=segment if strategy=="full_gap_chunk" else segment[:, -32:]
                    def run_recompute():
                        recovered=clone_cache(source,full)
                        feed_block(model,recovered,replay_ids,last_only=True)
                        return recovered
                    a,phases["recovery"]=measure(run_recompute)
                if narrow:
                    _,phases["switch_full"]=measure(lambda:a.select(full))
                _,phases["post"]=measure(lambda:token_loop(a,model,post,guard))
                end=time.perf_counter()
                record={"phase":phases,"request_wall_seconds":end-before,
                        "peak_bytes":torch.cuda.max_memory_allocated(),
                        "physical_cache_bytes":state_bytes(base),"input_token_buffer_bytes":segment.numel()*segment.element_size(),
                        "hidden_trace_bytes":sum(x.numel()*x.element_size() for v in traces.values() for x in v)
                          if strategy in {"freeze_log","local_token","local_chunk"} else 0}
                if strategy in {"freeze_log","local_token","local_chunk"}:
                    del traces
                visits.append(record)
            results.append({"gap":gap,"strategy":strategy,"warmup":visits[0],"timed":visits[1:],
                           "input_sha256":row["input_sha256"]})
            write(out/"samples.json",results)
            print(gap,strategy,round(statistics.median(x["request_wall_seconds"] for x in visits[1:]),4),flush=True)
    # Capture operator attribution separately from benchmark repeats.
    profiles=[]
    for path,width in (("full",full),("indexed",gradient),("prefix",contiguous)):
        base=Session(528,full)
        base.feed(model,ids[:, :512])
        base.select(width)
        exclusivity()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as profile:
            token_loop(base,model,ids[:, 512:528],guard)
            torch.cuda.synchronize()
        for e in profile.key_averages(group_by_input_shape=True):
            profiles.append({"path":path,"operator":e.key,"calls":e.count,
                             "cpu_self_us":e.self_cpu_time_total,"device_self_us":e.self_device_time_total,"input_shapes":e.input_shapes})
    # Both end-to-end narrow paths use the Phase 3A adapter; this isolated
    # projection/readout gather benchmark distinguishes a real slice from indexing.
    first = model.backbone.layers[0].mixer
    ncols = gradient[0].active.numel() * first.headdim
    chosen=(gradient[0].active[:,None]*first.headdim+torch.arange(first.headdim,device="cuda")).flatten()
    weight = first.out_proj.weight
    micro = {}
    for kind, op in (("prefix_view",lambda:weight[:,:ncols]),("prefix_contiguous",lambda:weight[:,:ncols].contiguous()),
                     ("indexed_copy",lambda:weight.index_select(1,chosen))):
        op()
        values=[]
        for _ in range(5):
            _, m=measure(lambda:[op() for _ in range(32)])
            values.append(m)
        micro[kind]=values
    write(out/"selection-microbenchmark.json",{"shapes":[list(weight.shape),ncols],"measurements":micro,"calls_per_sample":32})
    write(out/"operator-profile.json",profiles)
    write(out/"summary.json",{"status":"PASS","strategies":len(results),"repeats":3,"model":args.model,
          "timing_scope":"One GPU, warm runs. Python dispatch and synchronization included in request wall time."})
    seal(out)


if __name__=="__main__":
    main()
