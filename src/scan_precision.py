"""Opt-in project-local native Triton precision patch; no site package edits."""
def enable():
    import mamba_ssm.ops.triton.ssd_combined as combined
    import mamba_ssm.ops.triton.ssd_chunk_state as state
    import mamba_ssm.ops.triton.ssd_chunk_scan as scan
    import ssd_precision_cuda as fixed
    for name in ['_chunk_cumsum_fwd','_chunk_state_fwd','_chunk_scan_fwd']:
        setattr(combined,name,getattr(fixed,name))
    state._chunk_cumsum_fwd=fixed._chunk_cumsum_fwd
    state._chunk_state_fwd=fixed._chunk_state_fwd
    scan._chunk_scan_fwd=fixed._chunk_scan_fwd
