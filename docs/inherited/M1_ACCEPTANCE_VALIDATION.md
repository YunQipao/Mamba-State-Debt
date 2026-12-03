# M1 correctness supplement: validation record

Date: 2026-10-23 (UTC)  
Baseline commit: `3f155f04a589db9466796167e7bbc5785f6477b6`  
Branch: `main`  
Initial worktree: clean. Existing experiment CSV files were not changed.

## Environment

- Python: `/media/sda1/iic_data/anaconda3/envs/elasticmamba126/bin/python` (3.10)
- PyTorch: `2.11.0+cu126`; CUDA build `12.6`
- `mamba_ssm`: `2.3.2.post1`
- Triton and `causal_conv1d` are importable.
- CUDA availability: false; device count: 0. NVML initialization also warns that it cannot initialize.
- `pytest` is not installed in this environment.
- Constructed reference mixer: FP32 CPU, `d_model=256`, `d_state=64`, `ngroups=4`, `headdim=32`, 16 heads.

Native `Mamba2.forward` and `Mamba2.step` were both attempted on CPU. Both fail in the installed selective-state CUDA path with `RuntimeError: Expected x.is_cuda() to be true, but got false.` Therefore native-vs-elastic fused execution and the CUDA scan alignment test cannot be completed here. No substitute history replay was used.

## Issues confirmed and fixes

1. `step` explicitly evaluated the SSM recurrence but, when `rmsnorm=False`, did not apply the official `SiLU(z)` gate before `out_proj`. `_finish` now applies that gate only on the no-RMSNorm branch.
2. Prefill wrote selected final SSM states with `ssm_state[:, active_heads].copy_(...)`. Advanced indexing returns a temporary, so this did not update the allocated cache. It now uses `index_copy_` on cache dimension 1.
3. Conv history assignment during Prefill failed to left-pad prefixes shorter than `d_conv - 1`. It now uses zero-left-padding, matching native `Mamba2.forward` behavior.

## Checks and outcomes

| Check | Outcome | Error / note |
|---|---|---|
| Eager token recurrence vs separate equation-level FP32 reference; RMSNorm on/off; full, `[0,1,2,3]`, `[0,2,4,6]`; batch 2, 9 tokens | PASS (manual invocation of added test body) | For each of 6 cases: output max/mean abs = 0; SSM max abs = 0; Conv max abs = 0. This validates the explicit recurrence and fixed-index state behavior, but is not a native CUDA kernel comparison. |
| Conv history construction for prefix lengths 1, 2, 3, 4, 16, 48, 128 | PASS (manual invocation) | Exact equality to zero-left-padded expected history. |
| Prefill SSM cache writeback with selected non-contiguous heads and isolated deterministic scan stub, prefix 2, 3, 4 | PASS (manual invocation) | Exact state equality; unselected state slices remained zero. This isolates cache indexing and does not validate the installed scan kernel. |
| `python -m py_compile elastic_mamba2_head_block.py test_elastic_mamba2_head_block_m1.py` | PASS | Syntax compilation only. |
| `git diff --check` | PASS | No whitespace errors. |
| Existing/new pytest suite | BLOCKED | `No module named pytest`. |
| Native Mamba2 batch Forward vs Prefill+Step; Elastic batch Forward vs Prefill+Step; native step output/state comparison | BLOCKED | No CUDA device; installed native selective-state path errors on CPU. |
| Requested full matrix of prefill lengths × decode lengths × RMSNorm × head sets, including final native Conv/SSM state comparison | NOT RUN | Requires CUDA plus pytest; not claimed as passed. |

The manual tests were invoked via a small in-memory pytest compatibility shim because pytest is absent. This is not equivalent to running pytest collection or the skipped CUDA test.

## Commands

Environment inspection:

```bash
/media/sda1/iic_data/anaconda3/envs/elasticmamba126/bin/python -c 'import torch,mamba_ssm; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count(), mamba_ssm.__version__)'
```

Requested suite command (currently blocked because pytest is not installed):

```bash
/media/sda1/iic_data/anaconda3/envs/elasticmamba126/bin/python -m pytest -q test_elastic_mamba2_head_block_m1.py
```

Syntax and whitespace checks:

```bash
/media/sda1/iic_data/anaconda3/envs/elasticmamba126/bin/python -m py_compile elastic_mamba2_head_block.py test_elastic_mamba2_head_block_m1.py
git diff --check
```

## Acceptance status

The three code-level defects above are fixed and have targeted CPU/reference checks. M1 is **not yet fully accepted for progression to M2**: the required native full-forward/incremental equivalence, full Prefill+Step output and final-state comparisons, and the requested length/configuration matrix remain unverified without a CUDA device and pytest. Re-run the suite on a machine with a usable CUDA GPU and pytest before treating M1 as complete.
