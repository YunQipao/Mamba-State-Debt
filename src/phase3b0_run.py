"""Checkpoint scan pilot, gated generalization and mechanical recovery contrasts."""
import argparse
import gc
import hashlib
import json
import os
import time

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from phase3a_dynamic import Session, make_plan, replay_local, restore, state_bytes
from phase3a_run import Guard, allocation, atomic, cache_metrics, divergence, parity_cache, steps, summarize_logits
from phase3b0_block import attach, clone_cache, feed_block, head_cache_errors, local_scan, replace_cache
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, sha, write
from runtime import assert_close
from scan_precision import enable

TOL = {"atol": .002, "rtol": .0002, "relative_l2": .00002}
A0 = "results/phase3a/a0-v1"
CAL = {"mamba2-130m":"results/private/calibration-review-130-v1/calibration.json",
       "mamba2-370m":"results/private/calibration-review-370-v1/calibration.json"}


def read(path):
    return json.loads(path.read_text())


def get_ids(row, cfg, cell):
    ids = torch.tensor(row["tokens"], device="cuda")[None]
    offset = cfg["prefix"] + cell["gap"]
    if row["task"] == "wiki":
        stop = offset + max(cfg["windows"])
        assert stop < ids.shape[1]
        return ids[:, :stop], ids[0, offset+1:stop+1]
    return ids, row["target_token"]


def warm_gate(model, cfg, rows, cells, orders, full, guard, output):
    """Exercise each unique width scope with the old native step and original tolerances."""
    seen = set()
    results = []
    for cell in cells:
        key = tuple(cell[k] for k in ("gap", "fraction", "mask", "scope"))
        if key in seen:
            continue
        seen.add(key)
        start = time.perf_counter()
        source = rows["wiki"][0]
        ids, _ = get_ids(source, cfg, cell)
        n, gap = cfg["prefix"], cell["gap"]
        checkpoint = Session(ids.shape[1], full)
        checkpoint.feed(model, ids[:, :n])
        narrow, _ = plan(model, cell, orders)
        metrics = {}
        for label, width in (("full",full),("narrow",narrow)):
            serial, block = (clone_cache(checkpoint, width) for _ in range(2))
            serial.record()
            reference = steps(serial, model, ids[:, n:n+gap], guard)
            actual = feed_block(model, block, ids[:, n:n+gap])
            m = {"gap_logits":assert_close(actual, reference, TOL),
                 "cache":parity_cache(block, serial)}
            assert m["cache"]["pass"], (key,label,"end cache")
            serial.select(full)
            block.select(full)
            r = steps(serial, model, ids[:, n+gap:n+gap+8], guard)
            v = feed_block(model, block, ids[:, n+gap:n+gap+8])
            m["post_logits"] = assert_close(v, r, TOL)
            if label == "narrow":
                l_token = replay_local(model, checkpoint, {i: history[:gap] for i, history in serial.trace.items()})
                # Compare on the identical frozen token-step inputs, not on BlockMixer's own history.
                l_chunk = local_scan(model, checkpoint, l_token,
                                     {i: history[:gap] for i, history in serial.trace.items()}, full)
                m["same_input_replay"] = parity_cache(l_chunk, l_token)
                assert m["same_input_replay"]["pass"], key
            metrics[label] = m
        results.append({"cell":cell["name"],"key":key,"seconds_including_compile":time.perf_counter()-start,
                        "checks":metrics,"status":"PASS"})
        atomic(output, results)
        print("gate", cell["name"], results[-1]["seconds_including_compile"], flush=True)
        gc.collect()
    return results


def plan(model, cell, orders):
    scope = cell["scope"]
    if scope != "middle_group":
        return allocation(model, cell, orders, 812)
    layers = len(model.backbone.layers)
    middle = layers//2
    count = round(model.backbone.layers[0].mixer.nheads*cell["fraction"])
    selections = {i: sorted(orders[i][:count]) for i in range(middle-2,middle+2)}
    return make_plan(model,selections),selections


def measure(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    event_first, event_last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    event_first.record()
    result = function()
    event_last.record()
    torch.cuda.synchronize()
    return result, {"wall_seconds":time.perf_counter()-start,"stream_seconds":event_first.elapsed_time(event_last)/1000}


def example(model, cfg, cell, row, full, orders, diagnostics=False):
    ids, target = get_ids(row, cfg, cell)
    n, g = cfg["prefix"], cell["gap"]
    segment, post = ids[:, n:n+g], ids[:, n+g:]
    checkpoint = Session(max(ids.shape[1], len(row.get("null_tokens", []))), full)
    torch.cuda.reset_peak_memory_stats()
    _, prefill = measure(lambda: checkpoint.feed(model,ids[:, :n]))
    reference = checkpoint.branch()
    _, full_gap = measure(lambda: feed_block(model,reference,segment,last_only=True))
    narrow, selected = plan(model,cell,orders)
    actual = clone_cache(checkpoint,narrow)
    histories = actual.record()
    suffix = min(32,g)
    split = g-suffix
    if diagnostics and split:
        feed_block(model,actual,segment[:, :split],last_only=True)
        polluted = actual.branch()
        feed_block(model,actual,segment[:, split:],last_only=True)
    else:
        polluted = checkpoint
        _, narrow_gap = measure(lambda: feed_block(model,actual,segment,last_only=True))
    actual.trace = None
    local, replay_time = measure(lambda: local_scan(model,checkpoint,actual,histories,full))
    candidates = {"full":reference.branch(),"freeze":actual.branch(),"local_all":local.branch()}
    if diagnostics:
        fresh = checkpoint.branch()
        feed_block(model,fresh,segment,last_only=True)
        candidates.update({"full_gap_recompute":fresh,"full_state_oracle":reference.branch()})
        candidates.update({"local_conv":restore(actual,local,narrow,"conv"),
                           "local_ssm":restore(actual,local,narrow,"ssm"),
                           "zero":actual.branch()})
        candidates["zero"].select(full,zero_reactivated=True)
        for mode in ("decay","shadow"):
            s = clone_cache(checkpoint,narrow)
            s.select(narrow,mode)
            steps(s,model,segment,Guard())
            candidates[mode] = s
        for label, indices in (("early",range(0,len(full)//3)),
                               ("middle",range(len(full)//3,2*len(full)//3)),
                               ("late",range(2*len(full)//3,len(full)))):
            candidates[f"full_oracle_{label}"] = replace_cache(actual,reference,indices)
        candidates["partial_local_suffix32"] = local_scan(
            model,polluted,actual,{i:[torch.cat(v,dim=1)[:, -suffix:]] for i,v in histories.items()},full,
        )
        candidates["selective_local_middle"] = local_scan(
            model,checkpoint,actual,{i:histories[i] for i in range(len(full)//3,2*len(full)//3)},full,
        )
        # Merge only the recomputed middle layers into A.
        candidates["selective_local_middle"] = replace_cache(actual,candidates["selective_local_middle"],
                                                              range(len(full)//3,2*len(full)//3))
        p = clone_cache(polluted,full)
        feed_block(model,p,segment[:, -suffix:],last_only=True)
        candidates["partial_full_suffix32"] = p
    scores = {}
    for name, session in candidates.items():
        session.select(full)
        y = feed_block(model,session,post)
        if name == "full":
            baseline = y
        scores[name] = {"scores":summarize_logits(y,baseline,target,row["task"],row.get("label_ids"),cfg["windows"])}
    if row["task"]=="recall":
        null_ids=torch.tensor(row["null_tokens"][n+g:],device="cuda")[None]
        y=feed_block(model,reference.branch(),null_ids)
        scores["full_null"]=summarize_logits(y,y,target,"recall",row["label_ids"],cfg["windows"])
    layers = divergence(actual,local,reference) if diagnostics else None
    return {"id":row["id"],"family_id":row["family_id"],"input_sha256":row["input_sha256"],
            "task":row["task"],"case":cell["name"],"strategies":scores,"selected":selected,
            "decomposition":layers,"heads":head_cache_errors(actual,local,reference,narrow) if diagnostics else None,
            "boundary":cache_metrics(local,reference) if diagnostics else None,
            "time":{"prefill":prefill,"full_gap":full_gap,"local_scan":replay_time,
                    "narrow_gap":narrow_gap if not(diagnostics and split) else None},
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"cache_bytes":state_bytes(checkpoint),
            "trace_bytes":sum(x.numel()*x.element_size() for v in histories.values() for x in v)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--stage",choices=["pilot","confirmation","diagnostics"],required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    cfg=read(ROOT/args.config)
    torch.manual_seed(cfg["seed"])
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert os.environ["TRITON_F32_DEFAULT"]=="ieee" and os.environ["STATE_DEBT_SCAN_PRECISION"]=="fp64_cumsum"
    enable()
    torch.empty(1,device="cuda")
    torch.cuda.synchronize()
    exclusivity()
    out=ROOT/args.output
    if (out/"seal.json").exists():
        return
    out.mkdir(parents=True,exist_ok=args.resume)
    journal=out/"rows"
    journal.mkdir(exist_ok=True)
    root=ROOT/cfg["data_root"]
    a0=ROOT/A0
    assert read(a0/"summary.json")["passed"] == 20
    for key in ("phase3a_dynamic.py","elastic_mamba2_head_block.py","ssd_precision_cuda.py"):
        assert sha(ROOT/"src"/key)==read(a0/"provenance.json")["critical_file_sha256"]["src/"+key]
    cal=ROOT/CAL[args.model]
    assert sha(cal)==read(cal.parent/"seal.json")["files"]["calibration.json"]["sha256"]
    orders=read(cal)["orders"]
    files=[args.config,CAL[args.model],str(cal.parent.relative_to(ROOT)/"seal.json"),
           A0+"/seal.json",A0+"/provenance.json",A0+"/summary.json",
           cfg["data_root"]+"/summary.json",cfg["data_root"]+"/seal.json"]
    split="confirmation" if args.stage=="confirmation" else "discovery"
    datasets={}
    for task in {"wiki",*(c["task"] for c in cfg["cells"])}:
        name=f"{task}-{split}"
        path=root/(name+".jsonl")
        assert sha(path)==read(root/"summary.json")["manifest"][name]["sha256"]
        files.append(str(path.relative_to(ROOT)))
        datasets[task]=[json.loads(line) for line in path.read_text().splitlines()]
    if args.stage=="confirmation":
        lock=read(ROOT/cfg["lock"])
        assert lock["config_sha256"]==sha(ROOT/args.config)
        for relative,fingerprint in lock["files"].items():
            assert sha(ROOT/relative)==fingerprint, relative
            files.append(relative)
        files.extend([cfg["lock"],"PHASE3B0_PROTOCOL.md"])
    meta=capture({**cfg,**vars(args)},files,models=[args.model,"gpt-neox-20b"])
    if (out/"provenance.json").exists():
        old=read(out/"provenance.json")
        for k in ("git_commit","artifact_sha256","critical_file_sha256","precision_profile","executing_modules"):
            assert meta[k]==old[k],k
        assert {k:v for k,v in meta["config"].items() if k!="resume"} == {k:v for k,v in old["config"].items() if k!="resume"}
        write(out/f"attempt-{time.time_ns()}.json",meta)
    else:
        write(out/"provenance.json",meta)
    model=MambaLMHeadModel.from_pretrained(str(ROOT/"assets/models"/args.model),device="cuda",dtype=torch.float32).eval()
    attach(model)
    full=make_plan(model)
    guard=Guard()
    if args.stage in {"pilot","diagnostics"} and not (out/"gates-complete.json").exists():
        gates=warm_gate(model,cfg,datasets,cfg["cells"],orders,full,guard,out/"gate.json")
        write(out/"gates-complete.json",{"status":"PASS","checks":len(gates)})
    start=time.monotonic()
    paths=[]
    for cell in cfg["cells"]:
        cohort=datasets[cell["task"]][:cell["count"]]
        assert len(cohort)==cell["count"]
        for i,row in enumerate(cohort,1):
            pth=journal/(hashlib.sha256((cell["name"]+"/"+row["id"]).encode()).hexdigest()+".json")
            paths.append(pth)
            if pth.exists():
                assert read(pth)["input_sha256"]==row["input_sha256"]
                continue
            guard.check()
            t=time.monotonic()
            try:
                r=example(model,cfg,cell,row,full,orders,args.stage=="diagnostics")
            except Exception as exc:
                atomic(out/f"failure-{time.time_ns()}.json",{"cell":cell,"id":row["id"],"error":repr(exc)})
                raise
            r["wall_seconds"]=time.monotonic()-t
            atomic(pth,r)
            if i==1 or i%16==0 or i==len(cohort):
                print(args.model,cell["name"],i,len(cohort),round(r["wall_seconds"],3),flush=True)
            gc.collect()
    records=[read(path) for path in paths]
    (out/"raw.jsonl").write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in records))
    write(out/"summary.json",{"status":"PASS","rows":len(records),"model":args.model,"stage":args.stage,
          "raw_sha256":sha(out/"raw.jsonl"),"elapsed_last_attempt_seconds":time.monotonic()-start,
          "sample_wall_seconds":sum(r["wall_seconds"] for r in records),
          "peak_allocated_bytes":max(r["peak_allocated_bytes"] for r in records)})
    seal(out)


if __name__=="__main__":
    main()
