"""Teacher-forced scheduled trajectories, paired recovery metrics and atomic evidence."""
import argparse
import gc
import hashlib
import json
import math
import os
import time
import traceback

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from phase3a_dynamic import Session, attach_schedule, make_plan, replay_local, restore, state_bytes
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, sha, write
from runtime import errors
from scan_precision import enable

DYNAMIC_STATES = {"freeze", "zero", "decay", "shadow"}
ORACLES = {"local_missing": "missing", "local_all": "all", "local_conv": "conv", "local_ssm": "ssm"}
TOL = {"atol": 0.002, "rtol": 0.0002, "relative_l2": 0.00002}


def allocation(model, cell, orders, random_seed):
    total_layers = len(model.backbone.layers)
    nheads = model.backbone.layers[0].mixer.nheads
    retained = max(1, round(cell["fraction"] * nheads))
    anchor = {j for i in (0, 1, 5, 15, 20, 21, 22, 23)
              for j in range(i * (total_layers // 24), (i + 1) * (total_layers // 24))}
    scopes = {"all": range(total_layers), "first": [0], "middle": [total_layers // 2],
              "last": [total_layers - 1], "anchor": [5 * (total_layers // 24)]}
    layers = list(scopes[cell["scope"]])
    counts = {i: retained for i in layers}
    if cell["mask"] == "anchor":
        assert cell["scope"] == "all"
        nonanchors = sorted(set(layers) - anchor)
        removed, remainder = divmod((nheads - retained) * total_layers, len(nonanchors))
        counts = {i: nheads for i in layers}
        for j, i in enumerate(nonanchors):
            counts[i] -= removed + (j < remainder)
        assert sum(counts.values()) == total_layers * retained and min(counts.values()) > 0
    selections = {}
    for i, count in counts.items():
        ranking = orders[i]
        if cell["mask"] == "random":
            ranking = torch.randperm(nheads, generator=torch.Generator().manual_seed(1000*random_seed + i)).tolist()
        selections[i] = sorted(ranking[:count])
    return make_plan(model, selections), selections


class Guard:
    def __init__(self):
        self.check_at = 0

    def check(self):
        if time.monotonic() >= self.check_at:
            exclusivity()
            self.check_at = time.monotonic() + 2


def steps(session, model, ids, guard):
    outputs = []
    for column in ids.split(1, dim=1):
        guard.check()
        outputs.append(session.feed(model, column)[0, 0])
    return torch.stack(outputs)


def divergence(a, local, full):
    layers = {}
    for i in a.cache:
        stats = {}
        for label, a_tensor, l_tensor, f_tensor in zip(("conv", "ssm"), a.cache[i], local.cache[i], full.cache[i]):
            av, lv, fv = (x.flatten().double() for x in (a_tensor, l_tensor, f_tensor))
            local_error, cross_error = av - lv, lv - fv
            total = av - fv
            local_norm, cross_norm, full_norm = local_error.norm(), cross_error.norm(), fv.norm().clamp_min(1e-12)
            dot = torch.dot(local_error, cross_error)
            reset = (total - local_error - cross_error).abs().max()
            stats[label] = {
                "local_relative_l2": float(local_norm / full_norm),
                "cross_relative_l2": float(cross_norm / full_norm),
                "total_relative_l2": float(total.norm() / full_norm),
                "cross_dot_over_reference_sq": float(dot / full_norm.square()),
                "cosine": float(dot / (local_norm * cross_norm)) if local_norm * cross_norm > 1e-24 else None,
                "decomposition_max_abs_residual": float(reset),
                "cross_max_abs": float(cross_error.abs().max()),
            }
        layers[str(i)] = stats
    return layers


def cache_metrics(session, reference):
    return {str(i): {name: errors(value, target) for name, value, target in zip(("conv", "ssm"), pair, reference.cache[i])}
            for i, pair in session.cache.items()}


def parity_cache(session, reference):
    metrics = cache_metrics(session, reference)
    verdict = all(
        metrics[str(i)][name]["relative_l2"] <= TOL["relative_l2"]
        and torch.allclose(a, b, atol=TOL["atol"], rtol=TOL["rtol"])
        for i in session.cache
        for name, a, b in zip(("conv", "ssm"), session.cache[i], reference.cache[i])
    )
    return {"pass": verdict, "layers": metrics}


def summarize_logits(logits, full_logits, target, task, labels, windows):
    logp = logits.float().log_softmax(-1)
    fullp = full_logits.float().log_softmax(-1)
    if task == "recall":
        ans = int(target)
        four = logits[-1, labels].double().log_softmax(0)
        return {
            "answer_nll": float(-logp[-1, ans]), "answer_probability": float(logp[-1, ans].exp()),
            "four_answer_probability": float(four[labels.index(ans)].exp()),
            "four_logits": logits[-1, labels].tolist(),
            "correct": int(labels[int(four.argmax())] == ans),
            "correct_unrestricted": int(int(logits[-1].argmax()) == ans),
            "prediction": labels[int(four.argmax())],
        }
    nll = -logp.gather(-1, target[:, None]).squeeze(-1)
    full_nll = -fullp.gather(-1, target[:, None]).squeeze(-1)
    kl = (fullp.exp() * (fullp - logp)).sum(-1)
    return {
        "token_nll": nll.tolist(), "token_kl": kl.tolist(),
        "windows": {
            str(w): {
                "nll": float(nll[:w].mean()), "ppl": math.exp(float(nll[:w].mean())),
                "delta_nll": float((nll[:w] - full_nll[:w]).mean()),
                "kl_full_to_strategy": float(kl[:w].mean()),
            } for w in windows
        },
    }


def run_example(model, cfg, cell, row, full_plan, narrow, selected, guard):
    prefix, gap = cfg["prefix"], cell["gap"]
    boundary = prefix + gap
    all_ids = torch.tensor(row["tokens"], device="cuda")[None]
    if row["task"] == "wiki":
        post = max(cfg["windows"])
        ids = all_ids[:, :boundary + post]
        assert ids.shape[1] == boundary + post and all_ids.shape[1] > boundary + post
        target = all_ids[0, boundary+1:boundary+post+1]
        assert target.numel() == post
    else:
        ids = all_ids
        assert ids.shape[1] > boundary
        target = row["target_token"]
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    event_first, event_last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    event_first.record()
    capacity = max(ids.shape[1], len(row.get("null_tokens", ())))
    checkpoint = Session(capacity, full_plan)
    checkpoint.feed(model, ids[:, :prefix])
    gap_ids, post_ids = ids[:, prefix:boundary], ids[:, boundary:]
    full = checkpoint.branch()
    steps(full, model, gap_ids, guard)
    results = {}
    candidates = {"full": full.branch()}
    needed = set(cell["strategies"])
    narrow_paths = set(needed & DYNAMIC_STATES) - {"zero"}
    narrow_paths.add("freeze")
    if cell.get("verify_shadow"):
        narrow_paths.add("shadow")
    trace_bytes = 0
    actual = None
    traces = None
    gap_parity = {}
    freeze_gap = None
    for policy in sorted(narrow_paths, key=lambda value: (value != "freeze", value)):
        run = checkpoint.branch()
        run.select(narrow, policy)
        traces = run.record() if policy == "freeze" and needed.intersection(ORACLES) else traces
        gap_logits = steps(run, model, gap_ids, guard)
        run.trace = None
        if policy == "freeze":
            actual = run
            freeze_gap = gap_logits
        else:
            gap_parity[policy] = errors(gap_logits, freeze_gap)
        candidates[policy] = run.branch()
    if "zero" in needed:
        candidates["zero"] = actual.branch()
        candidates["zero"].select(full_plan, zero_reactivated=True)
    if "static" in needed:
        static = Session(ids.shape[1], narrow)
        static.feed(model, ids[:, :prefix])
        steps(static, model, gap_ids, guard)
        candidates["static"] = static
    decomposition = None
    shadow_parity = None
    local_missing_parity = None
    if traces is not None:
        trace_bytes = sum(x.numel() * x.element_size() for history in traces.values() for x in history)
        local = replay_local(model, checkpoint, traces)
        decomposition = divergence(actual, local, full)
        if "shadow" in candidates:
            shadow_parity = parity_cache(local, candidates["shadow"])
            if not shadow_parity["pass"]:
                raise ValueError("Replay and shadow differ above A0 tolerance")
        for strategy, policy in ORACLES.items():
            if strategy in needed:
                candidates[strategy] = restore(actual, local, narrow, policy)
        if "local_missing" in candidates:
            local_missing_parity = parity_cache(candidates["local_missing"], local)
    if "state_oracle" in needed:
        candidates["state_oracle"] = restore(actual, full, narrow, "all")
    if "recompute" in needed:
        recomputed = Session(ids.shape[1], full_plan)
        recomputed.feed(model, ids[:, :boundary])
        candidates["recompute"] = recomputed
    base_logits = None
    for name in cell["strategies"]:
        s = candidates[name]
        if name != "static":
            s.select(full_plan)
        cache = cache_metrics(s, full)
        logits = steps(s, model, post_ids, guard)
        if name == "full":
            base_logits = logits
        results[name] = {
            "scores": summarize_logits(logits, base_logits, target, row["task"], row.get("label_ids"), cfg["windows"]),
            "boundary_cache_vs_full": cache, "post_logit_error_vs_full": errors(logits, base_logits),
        }
    if row["task"] == "recall":
        null_ids = torch.tensor(row["null_tokens"][boundary:], device="cuda")[None]
        null = steps(full.branch(), model, null_ids, guard)
        results["full_null"] = summarize_logits(null, null, target, "recall", row["label_ids"], cfg["windows"])
    event_last.record()
    torch.cuda.synchronize()
    return {
        "id": row["id"], "family_id": row["family_id"], "task": row["task"], "input_sha256": row["input_sha256"],
        "case": cell["name"], "cell": cell, "selected_heads": selected, "strategies": results,
        "null_input_sha256": row.get("null_sha256"),
        "trace_decomposition": decomposition, "replay_shadow_parity": shadow_parity,
        "missing_vs_all_parity": local_missing_parity,
        "gap_logit_error_vs_freeze": gap_parity, "physical_cache_bytes": state_bytes(full),
        "raw_oracle_trace_bytes": trace_bytes, "synchronized_wall_seconds": time.perf_counter() - start,
        "gpu_stream_elapsed_seconds": event_first.elapsed_time(event_last) / 1000,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "score_convention": "after first full-width token at boundary, target next token",
    }


def read_json(path):
    return json.loads(path.read_text())


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    write(temp, value)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = read_json(ROOT / args.config)
    out = ROOT / args.output
    if out.exists() and not args.resume:
        raise ValueError("An existing run requires --resume")
    if (out / "seal.json").exists():
        print("Already sealed; no examples repeated")
        return
    out.mkdir(parents=True, exist_ok=True)
    journal = out / "rows"
    journal.mkdir(exist_ok=True)
    split = "confirmation" if args.stage == "confirmation" else "discovery"
    cells = cfg["stages"][args.stage]
    gate = ROOT / cfg["gate_summary"]
    data = ROOT / cfg["data_root"]
    cal = ROOT / cfg["model_calibration"][args.model]
    calibration = read_json(cal)
    assert calibration["gradient_path_status"] == "VERIFIED_NATIVE_PLUS_FP64_MIXER_VJP"
    assert read_json(cal.parent / "seal.json")["files"]["calibration.json"]["sha256"] == sha(cal)
    assert read_json(gate)["status"] == "PASS"
    assert read_json(gate.parent / "seal.json")["files"]["summary.json"]["sha256"] == sha(gate)
    for filename in ("phase3a_dynamic.py", "elastic_mamba2_head_block.py", "ssd_precision_cuda.py"):
        original = read_json(gate.parent / "provenance.json")["critical_file_sha256"]["src/" + filename]
        assert sha(ROOT / "src" / filename) == original
    datasets = {}
    tasks = {c["task"] for c in cells}
    for task in tasks:
        path = data / f"{task}-{split}.jsonl"
        expected = read_json(data / "summary.json")["manifest"][f"{task}-{split}"]["sha256"]
        assert sha(path) == expected
        datasets[task] = [json.loads(line) for line in path.read_text().splitlines()]
    if split == "confirmation":
        lock = read_json(ROOT / cfg["confirmation_lock"])
        assert lock["config_sha256"] == sha(ROOT / args.config)
        assert lock["inputs"] == {task: sha(data / f"{task}-{split}.jsonl") for task in tasks}
        for name, expected in lock["pilot_seals"].items():
            assert expected == sha(data.parent / name / "seal.json"), name
    torch.manual_seed(cfg["seed"])
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert os.getenv("TRITON_F32_DEFAULT") == "ieee"
    assert os.getenv("STATE_DEBT_SCAN_PRECISION") == cfg["precision_profile"]
    enable()
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    exclusivity()
    files = [ROOT / args.config, gate, gate.parent / "provenance.json", gate.parent / "seal.json", cal,
             cal.parent / "seal.json", data / "summary.json", data / "seal.json",
             *(data / f"{task}-{split}.jsonl" for task in sorted(tasks))]
    if split == "confirmation":
        files.extend([ROOT / cfg["confirmation_lock"], ROOT / "PHASE3A_PROTOCOL.md"])
    meta = capture(
        {**cfg, **vars(args)}, [str(path.relative_to(ROOT)) for path in files],
        models=[args.model, "gpt-neox-20b"],
    )
    if (out / "provenance.json").exists():
        previous = read_json(out / "provenance.json")
        for key in ("git_commit", "artifact_sha256", "critical_file_sha256", "executing_modules", "distribution_versions", "precision_profile", "cuda_device"):
            assert previous[key] == meta[key], f"Resume mismatch: {key}"
        assert {k:v for k,v in previous["config"].items() if k != "resume"} == {k:v for k,v in meta["config"].items() if k != "resume"}
        atomic(out / f"attempt-{time.time_ns()}.json", meta)
    else:
        atomic(out / "provenance.json", meta)
    start = time.perf_counter()
    model = MambaLMHeadModel.from_pretrained(
        str(ROOT / "assets/models" / args.model), device=cfg["device"], dtype=torch.float32,
    ).eval()
    for layer in model.backbone.layers:
        layer.mixer.chunk_size = cfg["chunk_size"]
    attach_schedule(model)
    full = make_plan(model)
    guard = Guard()
    expected_ids = []
    for cell in cells:
        narrow, selections = allocation(model, cell, calibration["orders"], cfg["random_seed"])
        source_rows = datasets[cell["task"]][:cell["count"]]
        assert len(source_rows) == cell["count"]
        for i, row in enumerate(source_rows):
            key = hashlib.sha256((cell["name"] + "/" + row["id"]).encode()).hexdigest()
            path = journal / f"{key}.json"
            expected_ids.append(path)
            if path.exists():
                existing = read_json(path)
                assert existing["input_sha256"] == row["input_sha256"]
                assert existing["case"] == cell["name"]
                continue
            if time.perf_counter() - start > cfg["max_gpu_session_hours"] * 3600:
                raise RuntimeError("GPU session budget exhausted; journal retained")
            guard.check()
            try:
                result = run_example(model, cfg, cell, row, full, narrow, selections, guard)
                atomic(path, result)
            except Exception as exc:
                atomic(out / f"failure-{time.time_ns()}.json", {
                    "case": cell["name"], "id": row["id"], "error": repr(exc), "traceback": traceback.format_exc(),
                })
                raise
            if i == 0 or (i+1) % 4 == 0 or i+1 == len(source_rows):
                print(args.stage, args.model, cell["name"], i+1, "/", len(source_rows),
                      f'{result["synchronized_wall_seconds"]:.2f}s', flush=True)
            gc.collect()
    completed = [read_json(path) for path in expected_ids]
    (out / "raw.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in completed))
    summary = {
        "status": "PASS", "model": args.model, "stage": args.stage, "rows": len(completed),
        "raw_sha256": sha(out / "raw.jsonl"), "child_wall_last_attempt": time.perf_counter() - start,
        "completed_examples_wall_seconds": sum(r["synchronized_wall_seconds"] for r in completed),
        "gpu_stream_elapsed_seconds": sum(r["gpu_stream_elapsed_seconds"] for r in completed),
        "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in completed),
        "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in completed),
        "peak_trace_bytes": max(r["raw_oracle_trace_bytes"] for r in completed),
    }
    atomic(out / "summary.json", summary)
    seal(out)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
