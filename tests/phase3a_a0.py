"""CUDA dynamic-cache gate with learned checkpoints and a grouped Torch oracle."""
import argparse
import copy
import json
import os
import time
import traceback

import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.utils.generation import InferenceParams

from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from phase3a_dynamic import Heads, ScheduledMixer, Session, attach_schedule, make_plan, replay_local, restore
from recall_review import exclusivity
from review_provenance import ROOT, capture, seal, write
from runtime import assert_close, errors
from scan_precision import enable


def torch_step(mixer, hidden, conv, state, heads, policy):
    """Explicit convolution, recurrence and original-group normalization."""
    dt_width = mixer.nheads
    bc_width = mixer.ngroups * mixer.d_state
    z, raw, dt = F.linear(hidden[:, 0], mixer.in_proj.weight, mixer.in_proj.bias).split(
        (mixer.d_ssm, mixer.d_ssm + 2 * bc_width, dt_width), dim=-1,
    )
    conv.copy_(torch.cat((conv[..., 1:], raw[..., None]), dim=-1))
    projected = (conv * mixer.conv1d.weight[:, 0]).sum(-1)
    if mixer.conv1d.bias is not None:
        projected = projected + mixer.conv1d.bias
    x, b, c = F.silu(projected).split((mixer.d_ssm, bc_width, bc_width), dim=-1)
    b = b.reshape(-1, mixer.ngroups, mixer.d_state).repeat_interleave(mixer.nheads // mixer.ngroups, dim=1)
    c = c.reshape_as(b[:, :mixer.ngroups]).repeat_interleave(mixer.nheads // mixer.ngroups, dim=1)
    x = x.reshape(-1, mixer.nheads, mixer.headdim)
    delta = F.softplus(dt + mixer.dt_bias)
    decayed = state * torch.exp(-delta * mixer.A_log.exp())[..., None, None]
    updated = decayed + delta[..., None, None] * x[..., None] * b[..., None, :]
    if policy == "shadow":
        state.copy_(updated)
    elif policy == "decay":
        state.copy_(decayed)
    state[:, heads.active] = updated[:, heads.active]
    readout = (state * c[..., None, :]).sum(-1) + mixer.D[None, :, None] * x
    z = z.reshape_as(readout)
    y, columns = [], []
    for group in range(mixer.ngroups):
        selected = heads.active[heads.active // (mixer.nheads // mixer.ngroups) == group]
        if not selected.numel():
            continue
        value = readout[:, selected].flatten(1)
        gate = F.silu(z[:, selected]).flatten(1)
        if not mixer.norm_before_gate:
            value = value * gate
        cols = (selected[:, None] * mixer.headdim + torch.arange(mixer.headdim, device=z.device)).flatten()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + mixer.norm.eps)
        value = value * mixer.norm.weight[cols]
        if mixer.norm_before_gate:
            value = value * gate
        y.append(value)
        columns.append(cols)
    return F.linear(torch.cat(y, -1), mixer.out_proj.weight[:, torch.cat(columns)], mixer.out_proj.bias)[:, None]


def cache_check(actual, reference, compare):
    assert actual.keys() == reference.keys()
    return {
        str(i): {label: compare(a, b) for label, a, b in zip(("conv", "ssm"), pair, reference[i])}
        for i, pair in actual.items()
    }


def native(m, ids, prefix):
    params = InferenceParams(max_seqlen=ids.shape[1], max_batch_size=1)
    logits = [m(ids[:, :prefix], inference_params=params, num_last_tokens=1).logits]
    params.seqlen_offset = prefix
    for column in ids[:, prefix:].split(1, 1):
        logits.append(m(column, inference_params=params, num_last_tokens=1).logits)
        params.seqlen_offset += 1
    return logits, params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3a-a0.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg["seed"])
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert os.getenv("TRITON_F32_DEFAULT") == "ieee"
    assert os.getenv("STATE_DEBT_SCAN_PRECISION") == cfg["precision_profile"]
    assert cfg["tolerance"] == json.loads((ROOT / cfg["config_reference"]).read_text())["tolerance"]
    enable()
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    exclusivity()
    write(out / "provenance.json", capture(
        {**cfg, **vars(args)}, [args.config, cfg["config_reference"], cfg["data"]],
        models=cfg["models"],
    ))
    cases = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def compare(a, b):
        return assert_close(a, b, cfg["tolerance"])

    def run(name, function):
        try:
            evidence = function()
            row = {"case": name, "status": "PASS", "evidence": evidence}
        except Exception as exc:
            row = {"case": name, "status": "FAIL", "error": repr(exc), "traceback": traceback.format_exc()}
        cases.append(row)
        write(out / "cases.json", cases)
        print(name, row["status"], row.get("error", ""), flush=True)

    def reject(a, b):
        try:
            compare(a, b)
        except AssertionError:
            return errors(a, b)
        raise AssertionError("Negative control was not detected")

    for policy in ("freeze", "shadow", "decay"):
        for before in (False, True):
            def grouped(policy=policy, before=before):
                mixer = ScheduledMixer(Mamba2(
                    d_model=128, expand=2, d_state=32, headdim=32, ngroups=4,
                    norm_before_gate=before, layer_idx=0, device="cuda",
                ).eval())
                conv, state = mixer.allocate_inference_cache(1, 8)
                conv.normal_()
                state.normal_()
                ref_conv, ref_state = conv.clone(), state.clone()
                heads = Heads(torch.tensor([1, 2, 4, 7], device="cuda"), torch.tensor([0, 3, 5, 6], device="cuda"))
                evidence = []
                for _ in range(3):
                    hidden = torch.randn(1, 1, 128, device="cuda")
                    actual = mixer.policy_step(hidden, conv, state, heads, policy)
                    expected = torch_step(mixer, hidden, ref_conv, ref_state, heads, policy)
                    evidence.append({
                        "output": compare(actual, expected), "conv": compare(conv, ref_conv),
                        "ssm": compare(state, ref_state),
                    })
                return evidence
            run(f"grouped_torch/{policy}/norm_before={before}", grouped)

    prefix, gap, post = (cfg[name] for name in ("prefix_tokens", "narrow_tokens", "post_tokens"))
    tokens = json.loads((ROOT / cfg["data"]).read_text().splitlines()[0])["tokens"]
    ids = torch.tensor((tokens * 4)[:prefix + gap + post], device="cuda")[None]
    for name in cfg["models"]:
        exclusivity()
        model = MambaLMHeadModel.from_pretrained(str(ROOT / "assets/models" / name), device="cuda", dtype=torch.float32).eval()
        for layer in model.backbone.layers:
            layer.mixer.chunk_size = cfg["chunk_size"]
        native_logits, native_params = native(model, ids, prefix)
        fixed = copy.deepcopy(model)
        choices = {}
        for i, layer in enumerate(fixed.backbone.layers):
            layer.mixer = ElasticMamba2HeadBlock(layer.mixer).eval()
            choices[i] = [head for head in range(layer.mixer.nheads) if head not in {0, layer.mixer.nheads // 2}]
            layer.mixer.set_active_head_indices(choices[i])
        static_logits, static_params = native(fixed, ids, prefix)
        del fixed
        attach_schedule(model)
        full, narrow = make_plan(model), make_plan(model, choices)

        def width_identity():
            session = Session(ids.shape[1], full)
            actual = [session.feed(model, ids[:, :prefix])]
            session.select(make_plan(model, {i: list(range(l.mixer.nheads)) for i, l in enumerate(model.backbone.layers)}))
            for t, column in enumerate(ids[:, prefix:].split(1, 1)):
                if t == gap:
                    session.select(full)
                actual.append(session.feed(model, column))
            return {"logits": [compare(a, b) for a, b in zip(actual, native_logits)],
                    "cache": cache_check(session.cache, native_params.key_value_memory_dict, compare)}
        run(name + "/100-percent", width_identity)

        checkpoint = Session(ids.shape[1], full)
        checkpoint.feed(model, ids[:, :prefix])
        def zero_gap():
            session = checkpoint.branch()
            session.select(narrow)
            session.select(full)
            actual = [session.feed(model, column) for column in ids[:, prefix:].split(1, 1)]
            return {"logits": [compare(a, b) for a, b in zip(actual, native_logits[1:])],
                    "cache": cache_check(session.cache, native_params.key_value_memory_dict, compare)}
        run(name + "/zero-gap", zero_gap)

        def fixed_identity():
            session = Session(ids.shape[1], narrow)
            actual = [session.feed(model, ids[:, :prefix])]
            actual.extend(session.feed(model, column) for column in ids[:, prefix:].split(1, 1))
            return {"logits": [compare(a, b) for a, b in zip(actual, static_logits)],
                    "cache": cache_check(session.cache, static_params.key_value_memory_dict, compare)}
        run(name + "/fixed-narrow", fixed_identity)

        actual, shadow = checkpoint.branch(), checkpoint.branch()
        trace = actual.record()
        actual.select(narrow)
        shadow.select(narrow, "shadow")
        narrow_logits = []
        for column in ids[:, prefix:prefix + gap].split(1, 1):
            narrow_logits.append((actual.feed(model, column), shadow.feed(model, column)))
        actual.trace = None
        local = replay_local(model, checkpoint, trace)
        run(name + "/same-input-replay", lambda: {
            "gap_logits": [compare(a, b) for a, b in narrow_logits],
            "shadow": cache_check(local.cache, shadow.cache, compare),
            "missing": cache_check(restore(actual, local, narrow, "missing").cache, local.cache, compare),
        })

        def zero_policy():
            session = actual.branch()
            session.select(full, zero_reactivated=True)
            for i in narrow:
                active, inactive = narrow[i]
                before = actual.cache[i][1]
                state = session.cache[i][1]
                assert torch.equal(state[:, active], before[:, active])
                assert not torch.count_nonzero(state[:, inactive])
            session.feed(model, ids[:, prefix + gap:prefix + gap + 1])
            return {"reactivated_zero_before_update": True}
        run(name + "/zero-reactivation", zero_policy)

        def branch_reset():
            for source, branch in ((checkpoint, actual), (actual, shadow), (actual, local)):
                assert all(a.data_ptr() != b.data_ptr() for i in source.cache for a, b in zip(source.cache[i], branch.cache[i]))
            session = actual.branch()
            saved = session.cache[0][1].clone()
            session.cache[0][1].zero_()
            compare(actual.cache[0][1], saved)
            session.reset()
            session.select(full)
            compare(session.feed(model, ids[:, :prefix]), native_logits[0])
            return cache_check(session.cache, checkpoint.cache, compare)
        run(name + "/branch-reset", branch_reset)

        def negatives():
            conv, state = local.cache[0]
            try:
                make_plan(model, {0: [0, 0]})
            except ValueError:
                pass
            else:
                raise AssertionError("Duplicate head indices were accepted")
            result = {
                "wrong_head": reject(state.roll(1, dims=1), state),
                "omitted_conv": reject(torch.zeros_like(conv), conv),
                "wrong_state": reject(torch.zeros_like(state), state),
            }
            corrupted = local.branch()
            corrupted.cache[0][0].zero_()
            clean = local.branch()
            clean.select(full)
            corrupted.select(full)
            token = ids[:, prefix + gap:prefix + gap + 1]
            result["conv_corruption_logits"] = reject(corrupted.feed(model, token), clean.feed(model, token))
            return result
        run(name + "/negative-controls", negatives)
        del model, native_params, static_params, actual, shadow, local, checkpoint
        torch.cuda.empty_cache()
    summary = {
        "status": "PASS" if all(row["status"] == "PASS" for row in cases) else "FAIL",
        "cases": len(cases), "passed": sum(row["status"] == "PASS" for row in cases),
        "wall_seconds": time.perf_counter() - start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write(out / "summary.json", summary)
    seal(out)
    print(json.dumps(summary))
    raise SystemExit(summary["status"] != "PASS")


if __name__ == "__main__":
    main()
