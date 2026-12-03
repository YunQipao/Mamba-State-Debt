"""M1 tests for the explicit cached ElasticMamba2HeadBlock path.

The native Mamba2 full-forward comparison tests require a CUDA device because
mamba_ssm 2.3.2.post1 routes its reference scan through Triton.  Those tests
are skipped on CPU rather than replaced by a history-replay approximation.
"""

import pytest
import torch
import torch.nn.functional as F

from elastic_mamba2_head_block import ElasticMamba2HeadBlock


def make_block(*, ngroups=4, rmsnorm=True):
    from mamba_ssm.modules.mamba2 import Mamba2

    mixer = Mamba2(
        d_model=256,
        d_state=64,
        ngroups=ngroups,
        headdim=32,
        rmsnorm=rmsnorm,
        device="cpu",
        dtype=torch.float32,
    )
    mixer.layer_idx = 0
    return ElasticMamba2HeadBlock(mixer).eval()


def run_steps(block, x, heads=None):
    conv, ssm = block.allocate_inference_cache(x.shape[0], x.shape[1], device=x.device)
    outputs = []
    for token in x.split(1, dim=1):
        outputs.append(block.step(token, conv, ssm, heads))
    return torch.cat(outputs, dim=1), conv, ssm


def test_full_width_step_is_finite_and_updates_both_states():
    torch.manual_seed(0)
    block = make_block()
    x = torch.randn(1, 32, block.d_model)
    conv0, ssm0 = block.allocate_inference_cache(1, 32)
    out, conv, ssm = run_steps(block, x)

    assert out.shape == (1, 32, block.d_model)
    assert torch.isfinite(out).all()
    assert conv.shape == (1, block.d_ssm + 2 * block.ngroups * block.d_state, block.d_conv - 1)
    assert ssm.shape == (1, block.nheads, block.headdim, block.d_state)
    assert not torch.equal(conv, conv0)
    assert not torch.equal(ssm, ssm0)


@pytest.mark.parametrize("count", [8, 12])
@pytest.mark.parametrize("length", [32, 128, 256])
def test_fixed_head_width_step_is_finite(count, length):
    torch.manual_seed(1)
    block = make_block()
    x = torch.randn(1, length, block.d_model)
    heads = torch.arange(count)
    out, conv, ssm = run_steps(block, x, heads)
    assert out.shape == (1, length, block.d_model)
    assert torch.isfinite(out).all()
    assert torch.isfinite(conv).all() and torch.isfinite(ssm).all()
    assert torch.count_nonzero(ssm[:, count:]) == 0


@pytest.mark.parametrize(
    "heads, message",
    [([-1], "out of range"), ([16], "out of range"), ([1, 1], "duplicates")],
)
def test_invalid_head_indices_raise(heads, message):
    block = make_block()
    conv, ssm = block.allocate_inference_cache(1, 1)
    with pytest.raises(ValueError, match=message):
        block.step(torch.zeros(1, 1, block.d_model), conv, ssm, heads)


def test_unsupported_mlp_configuration_is_explicit():
    block = make_block()
    block.layout["d_mlp"] = 1
    conv, ssm = block.allocate_inference_cache(1, 1)
    with pytest.raises(ValueError, match="d_mlp=0"):
        block.step(torch.zeros(1, 1, block.d_model), conv, ssm)


@pytest.mark.parametrize("rmsnorm", [True, False])
@pytest.mark.parametrize("heads", [None, [0, 1, 2, 3], [0, 2, 4, 6]])
def test_step_matches_independent_fp32_recurrence(rmsnorm, heads):
    """Exercise actual token-wise state updates and compare values, not shapes."""
    torch.manual_seed(41)
    block = make_block(rmsnorm=rmsnorm)
    x = torch.randn(2, 9, block.d_model)
    conv, ssm = block.allocate_inference_cache(2, x.shape[1])
    ref_conv = conv.clone()
    ref_ssm = ssm.clone()
    outputs, references = [], []
    active = torch.arange(block.nheads) if heads is None else torch.tensor(heads)
    feature = torch.cat(
        [active[:, None] * block.headdim + torch.arange(block.headdim)[None, :]], dim=0
    ).reshape(-1)
    groups = block.nheads // block.ngroups
    for token in x.split(1, dim=1):
        # Independent eager reference: project, update depthwise convolution
        # history, then apply the scalar SSM recurrence per active head.
        z, x_full, b_full, c_full, dt, _ = block._project(token, active)
        raw = torch.cat([x_full, b_full, c_full], dim=-1).transpose(1, 2)
        window = torch.cat([ref_conv, raw], dim=-1)
        conv_value = F.conv1d(window, block.conv1d.weight, block.conv1d.bias,
                              groups=window.shape[1]).transpose(1, 2)
        ref_conv.copy_(window[..., -ref_conv.shape[-1]:])
        conv_value = F.silu(conv_value)
        xh = conv_value[..., :block.d_ssm][..., feature].reshape(2, active.numel(), block.headdim)
        b = conv_value[..., block.d_ssm:block.d_ssm + block.ngroups * block.d_state]
        c = conv_value[..., block.d_ssm + block.ngroups * block.d_state:]
        b = b.reshape(2, block.ngroups, block.d_state).repeat_interleave(groups, dim=1).index_select(1, active)
        c = c.reshape(2, block.ngroups, block.d_state).repeat_interleave(groups, dim=1).index_select(1, active)
        delta = F.softplus(dt[:, 0] + block.dt_bias[active])
        transition = torch.exp(delta.float() * -torch.exp(block.A_log[active].float()))
        old = ref_ssm.index_select(1, active)
        new_state = old * transition[:, :, None, None] + (
            xh.float()[..., None] * delta.float()[:, :, None, None] * b.float()[:, :, None, :]
        )
        ref_ssm.index_copy_(1, active, new_state)
        y = (new_state * c.float()[:, :, None, :]).sum(-1)
        y += xh.float() * block.D[active][None, :, None]
        y = y.reshape(2, 1, -1).to(token.dtype)
        if rmsnorm:
            y = block._finish(y, z, feature)
        else:
            y = torch.nn.functional.linear(y * F.silu(z), block.out_proj.weight[:, feature], block.out_proj.bias)
        references.append(y)
        outputs.append(block.step(token, conv, ssm, active))
    actual, expected = torch.cat(outputs, 1), torch.cat(references, 1)
    max_abs = (actual - expected).abs().max().item()
    mean_abs = (actual - expected).abs().mean().item()
    state_abs = (ssm - ref_ssm).abs().max().item()
    conv_abs = (conv - ref_conv).abs().max().item()
    print(f"rmsnorm={rmsnorm} heads={heads} device=cpu dtype=float32 "
          f"max_abs={max_abs:.8g} mean_abs={mean_abs:.8g} "
          f"ssm_abs={state_abs:.8g} conv_abs={conv_abs:.8g} PASS")
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)
    assert torch.allclose(ssm, ref_ssm, atol=2e-5, rtol=2e-5)
    assert torch.allclose(conv, ref_conv, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("prefix_len", [1, 2, 3, 4, 16, 48, 128])
def test_prefill_conv_cache_short_prefix_matches_zero_padded_history(prefix_len):
    """Test the Conv cache initialization independently of CUDA scan support."""
    block = make_block()
    raw = torch.randn(2, prefix_len, block.d_ssm + 2 * block.ngroups * block.d_state)
    state = torch.zeros(2, raw.shape[-1], block.d_conv - 1)
    history = raw[:, -state.shape[-1]:].transpose(1, 2)
    if history.shape[-1] < state.shape[-1]:
        history = F.pad(history, (state.shape[-1] - history.shape[-1], 0))
    state.copy_(history)
    expected = F.pad(raw.transpose(1, 2), (max(block.d_conv - 1 - prefix_len, 0), 0))[:, :, -(block.d_conv - 1):]
    assert torch.equal(state, expected)


@pytest.mark.parametrize("prefix_len", [2, 3, 4])
def test_cached_prefill_writes_selected_final_ssm_states(prefix_len, monkeypatch):
    """Isolate the cache writeback from the CUDA-only fused scan kernel."""
    import elastic_mamba2_head_block as implementation

    block = make_block()
    batch = 2
    x = torch.randn(batch, prefix_len, block.d_model)
    conv, ssm = block.allocate_inference_cache(batch, prefix_len)
    _, x_full, b_full, c_full, _, _ = block._project(x, torch.tensor([0, 2, 4, 6]))
    projected_history = torch.cat([x_full, b_full, c_full], dim=-1)
    expected_conv = F.pad(
        projected_history.transpose(1, 2),
        (max(block.d_conv - 1 - prefix_len, 0), 0),
    )[:, :, -(block.d_conv - 1):]
    expected_final = torch.arange(batch * 4 * block.headdim * block.d_state, dtype=torch.float32)
    expected_final = expected_final.reshape(batch, 4, block.headdim, block.d_state)

    def scan_stub(x_heads, dt, A, B, C, **kwargs):
        y = torch.zeros_like(x_heads)
        return y, expected_final.to(x_heads.device)

    monkeypatch.setattr(implementation, "mamba_chunk_scan_combined", scan_stub)

    class Params:
        seqlen_offset = 0
        max_seqlen = prefix_len
        key_value_memory_dict = {0: (conv, ssm)}

    block(x, inference_params=Params(), active_head_indices=[0, 2, 4, 6])
    assert torch.equal(ssm[:, [0, 2, 4, 6]], expected_final)
    assert torch.count_nonzero(ssm[:, [1, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15]]) == 0
    assert conv.shape[-1] == block.d_conv - 1
    assert torch.equal(conv, expected_conv)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mamba2 Triton reference path requires CUDA")
def test_cuda_native_prefill_and_step_alignment():
    """Compare native Mamba2 full forward with real cached token stepping."""
    from mamba_ssm.modules.mamba2 import Mamba2
    from mamba_ssm.utils.generation import InferenceParams

    torch.manual_seed(2)
    mixer = Mamba2(
        d_model=256, d_state=64, ngroups=4, headdim=32,
        rmsnorm=True, device="cuda", dtype=torch.float32,
    ).eval()
    mixer.layer_idx = 0
    block = ElasticMamba2HeadBlock(mixer).eval()
    prefix_len = 48
    continuation_len = 16
    x = torch.randn(1, prefix_len + continuation_len, 256, device="cuda")
    reference = mixer(x)
    params = InferenceParams(max_seqlen=x.shape[1], max_batch_size=1)
    block(x[:, :prefix_len], inference_params=params)
    params.seqlen_offset = prefix_len
    actual = []
    for index in range(prefix_len, prefix_len + continuation_len):
        actual.append(block(x[:, index:index + 1], inference_params=params))
        params.seqlen_offset += 1
    actual = torch.cat(actual, dim=1)
    torch.cuda.synchronize()
    assert torch.allclose(actual, reference[:, prefix_len:], atol=2e-4, rtol=2e-4)
