"""Measure Conv/SSM divergence after resuming full width on discovery inputs."""
import argparse
import json

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from analyze_phase3a import verify_seal
from phase3a_dynamic import Session, make_plan, replay_local
from phase3a_run import Guard, divergence, parity_cache, steps
from phase3b0_block import attach, clone_cache, feed_block, local_scan
from phase3b0_run import CAL, get_ids, plan, read
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, sha, write
from scan_precision import enable


def probe(model, cfg, cell, row, full, orders, guard):
    ids, _ = get_ids(row, cfg, cell)
    prefix, gap = cfg["prefix"], cell["gap"]
    boundary = prefix + gap
    checkpoint = Session(ids.shape[1], full)
    checkpoint.feed(model, ids[:, :prefix])
    reference = checkpoint.branch()
    feed_block(model, reference, ids[:, prefix:boundary], last_only=True)
    narrow, _ = plan(model, cell, orders)
    actual = clone_cache(checkpoint, narrow)
    histories = actual.record()
    # Match the sealed diagnostics' 32-token suffix checkpoint split.
    feed_block(model, actual, ids[:, prefix:boundary-32], last_only=True)
    feed_block(model, actual, ids[:, boundary-32:boundary], last_only=True)
    actual.trace = None
    local = local_scan(model, checkpoint, actual, histories, full)
    segment = ids[:, prefix:boundary]
    native_reference = checkpoint.branch()
    native_actual = clone_cache(checkpoint, narrow)
    steps(native_reference, model, segment, guard)
    steps(native_actual, model, segment, guard)
    per_token = {i:torch.cat(chunks, dim=1).split(1, dim=1) for i,chunks in histories.items()}
    native_local = replay_local(model, checkpoint, per_token)
    native_checks = {name:parity_cache(block, native)
                     for name,block,native in (("full",reference,native_reference),
                                               ("freeze",actual,native_actual),
                                               ("local",local,native_local))}
    actual.select(full)
    windows = {"0": divergence(actual, local, reference)}
    for step in range(1, max(cfg["windows"]) + 1):
        guard.check()
        index = boundary + step - 1
        for path in (actual, local, reference):
            path.feed(model, ids[:, index:index+1])
        if step in cfg["windows"]:
            windows[str(step)] = divergence(actual, local, reference)
    return {"id":row["id"], "input_sha256":row["input_sha256"], "state_windows":windows,
            "native_boundary_checks":native_checks}


def scalar_differences(current, earlier):
    """Report drift of derived descriptors separately from native cache acceptance."""
    comparisons = {}
    for index, states in current.items():
        for state, values in states.items():
            for key, value in values.items():
                previous = earlier[index][state][key]
                if value is not None and previous is not None:
                    comparisons[key] = max(comparisons.get(key, 0.), abs(value-previous))
    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(CAL), required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg_path = "configs/phase3b0-diagnostics.json"
    cfg = read(ROOT/cfg_path)
    cell = next(c for c in cfg["cells"] if c["name"] == "all-g128")
    inputs = f'{cfg["data_root"]}/wiki-discovery.jsonl'
    split_summary = read(ROOT/cfg["data_root"]/"summary.json")
    assert sha(ROOT/inputs) == split_summary["manifest"]["wiki-discovery"]["sha256"]
    diagnostic = ROOT/args.diagnostics
    verify_seal(diagnostic)
    assert read(diagnostic/"summary.json")["model"] == args.model
    baseline = {r["id"]:r for r in map(json.loads, (diagnostic/"raw.jsonl").read_text().splitlines())
                if r["case"] == cell["name"]}
    rows = list(map(json.loads, (ROOT/inputs).read_text().splitlines()))[:2]
    assert len(rows) == 2

    torch.manual_seed(cfg["seed"])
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
    write(out/"provenance.json", capture({**vars(args), "case":cell, "windows":cfg["windows"], "rows":2},
          [cfg_path, inputs, calibration, args.diagnostics+"/seal.json", args.diagnostics+"/raw.jsonl"],
          models=[args.model]))
    model = MambaLMHeadModel.from_pretrained(str(ROOT/"assets/models"/args.model), device="cuda",
                                             dtype=torch.float32).eval()
    attach(model)
    full = make_plan(model)
    orders = read(ROOT/calibration)["orders"]
    guard = Guard()
    measurements = []
    for row in rows:
        result = probe(model, cfg, cell, row, full, orders, guard)
        earlier = baseline[row["id"]]
        assert result["input_sha256"] == earlier["input_sha256"]
        result["previous_boundary_scalar_max_abs_difference"] = scalar_differences(
            result["state_windows"]["0"], earlier["decomposition"])
        measurements.append(result)
        write(out/"measurements.json", measurements)
        assert all(r["pass"] for r in result["native_boundary_checks"].values()), row["id"]
    write(out/"summary.json", {"status":"PASS", "model":args.model, "rows":len(rows),
          "peak_allocated_bytes":torch.cuda.max_memory_allocated()})
    seal(out)
    print(args.model, "boundary and recovery windows verified", flush=True)


if __name__ == "__main__":
    main()
