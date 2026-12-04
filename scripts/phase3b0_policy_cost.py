"""Measure additional stop/update policies on the sealed timing input."""
import argparse
import gc
import json
import os
import time

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from analyze_phase3a import verify_seal
from phase3a_dynamic import Session, make_plan, state_bytes
from phase3a_run import Guard, allocation
from phase3b0_block import attach
from phase3b0_cost import token_loop
from phase3b0_run import CAL, measure, read
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, write
from scan_precision import enable


def run_request(model, widths, segments, strategy, guard):
    prefix, gap, post = segments
    full, narrow = widths
    guard.check()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    phases = {}
    session = Session(sum(s.shape[1] for s in segments), full)
    _, phases["prefill"] = measure(lambda: session.feed(model, prefix))
    policy = "freeze" if strategy == "zero" else strategy
    _, phases["switch_narrow"] = measure(lambda: session.select(narrow, policy))
    _, phases["gap"] = measure(lambda: token_loop(session, model, gap, guard))
    transition = "recovery" if strategy == "zero" else "switch_full"
    _, phases[transition] = measure(lambda: session.select(full, zero_reactivated=strategy == "zero"))
    _, phases["post"] = measure(lambda: token_loop(session, model, post, guard))
    elapsed = time.perf_counter() - started
    return {"phase":phases, "request_wall_seconds":elapsed, "peak_bytes":torch.cuda.max_memory_allocated(),
            "physical_cache_bytes":state_bytes(session), "input_token_buffer_bytes":gap.numel()*gap.element_size(),
            "hidden_trace_bytes":0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(CAL), required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    reference = ROOT/args.reference
    verify_seal(reference)
    assert read(reference/"summary.json")["model"] == args.model
    earlier = next(row for row in read(reference/"samples.json")
                   if row["gap"] == 128 and row["strategy"] == "full")
    data = read(reference/"provenance.json")["config"]["data"]
    row = json.loads((ROOT/data).read_text().splitlines()[0])
    assert row["input_sha256"] == earlier["input_sha256"]

    assert os.environ["TRITON_F32_DEFAULT"] == "ieee" and os.environ["STATE_DEBT_SCAN_PRECISION"] == "fp64_cumsum"
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    exclusivity()
    out = ROOT/args.output
    out.mkdir(parents=True, exist_ok=False)
    calibration = CAL[args.model]
    write(out/"provenance.json", capture({**vars(args), "warmups":1, "repeats":3, "prefill":512, "gap":128, "post":8},
          [data, calibration, args.reference+"/samples.json", args.reference+"/seal.json"], models=[args.model]))
    model = MambaLMHeadModel.from_pretrained(str(ROOT/"assets/models"/args.model), device="cuda",
                                             dtype=torch.float32).eval()
    attach(model)
    full = make_plan(model)
    narrow, _ = allocation(model, {"scope":"all", "mask":"gradient", "fraction":.83},
                           read(ROOT/calibration)["orders"], 0)
    ids = torch.tensor(row["tokens"], device="cuda")[None]
    prefix, gap, post = ids[:, :512], ids[:, 512:640], ids[:, 640:648]
    assert (prefix.shape[1], gap.shape[1], post.shape[1]) == (512, 128, 8)
    guard = Guard()
    results = []
    for strategy in ("zero", "decay", "shadow"):
        visits = [run_request(model, (full,narrow), (prefix,gap,post), strategy, guard) for _ in range(4)]
        results.append({"gap":128, "strategy":strategy, "input_sha256":row["input_sha256"],
                        "warmup":visits[0], "timed":visits[1:]})
        write(out/"samples.json", results)
        print(args.model, strategy, "timed", flush=True)
    write(out/"summary.json", {"status":"PASS", "model":args.model, "strategies":len(results), "repeats":3})
    seal(out)


if __name__ == "__main__":
    main()
