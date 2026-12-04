"""Checkpointed SSD scan and counterfactual probes for the frozen Phase 3A models."""
import torch
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from phase3a_dynamic import ScheduledMixer, Session, make_plan


class BlockMixer(ScheduledMixer):
    def scan(self, hidden, conv, state, heads, *, readout=True):
        z, x, b, c, dt, columns = self._project(hidden, heads.active)
        raw = torch.cat((x, b, c), dim=-1).transpose(1, 2).contiguous()
        history = torch.cat((conv, raw), dim=-1)
        convolved = causal_conv1d_fn(
            history, self.conv1d.weight[:, 0].contiguous(), self.conv1d.bias,
            activation=self.activation,
        )[..., self.d_conv:].transpose(1, 2)
        conv.copy_(history[..., -self.d_conv:])
        bc = self.ngroups * self.d_state
        x, b, c = convolved.split((self.d_ssm, bc, bc), dim=-1)
        active = heads.active
        result, final_state = mamba_chunk_scan_combined(
            x[..., columns].reshape(*x.shape[:2], active.numel(), self.headdim).contiguous(),
            dt.contiguous(), -self.A_log[active].float().exp(),
            self._bc(b, active), self._bc(c, active), chunk_size=self.chunk_size,
            D=self.D[active], dt_bias=self.dt_bias[active], dt_softplus=True,
            initial_states=state.index_select(1, active).contiguous(), return_final_states=True,
        )
        state.index_copy_(1, active, final_state.to(state.dtype))
        if readout:
            return self._finish(result.flatten(-2), z, columns)
        return None

    def forward(self, hidden, *, inference_params=None, **kwargs):
        session = getattr(inference_params, "width_session", None)
        if session is None or not getattr(session, "block_scan", False):
            return super().forward(hidden, inference_params=inference_params, **kwargs)
        if session.offset <= 0 or session.policy != "freeze":
            raise ValueError("Block scan requires a populated checkpoint and a fixed Freeze/full plan")
        if session.trace is not None and self.layer_idx in session.trace:
            session.trace[self.layer_idx].append(hidden.detach().clone())
        conv, state = session.cache[self.layer_idx]
        return self.scan(hidden, conv, state, session.plan[self.layer_idx])


def attach(model):
    for layer in model.backbone.layers:
        layer.mixer.chunk_size = 256
        layer.mixer = BlockMixer(layer.mixer).eval()


def feed_block(model, session, ids, *, last_only=False):
    if ids.ndim != 2 or ids.shape[0] != 1 or session.offset + ids.shape[1] > session.capacity:
        raise ValueError("Block inputs exceed checkpoint capacity")
    if ids.shape[1] == 0:
        raise ValueError("Empty block")
    session.block_scan = True
    try:
        logits = model(ids, inference_params=session.params, num_last_tokens=1 if last_only else 0).logits
    finally:
        session.block_scan = False
    session.params.seqlen_offset += ids.shape[1]
    return logits[0]


def clone_cache(session, plan):
    branch = session.branch()
    branch.select(plan)
    return branch


def local_scan(model, checkpoint, actual, histories, full_plan, *, tail=None):
    """Run full recurrence on recorded narrow hidden inputs held fixed."""
    result = (checkpoint if tail is None else actual).branch()
    for i, chunks in histories.items():
        hidden = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        if tail is not None:
            hidden = hidden[:, -tail:]
        model.backbone.layers[i].mixer.scan(
            hidden, *result.cache[i], full_plan[i], readout=False,
        )
    result.params.seqlen_offset = actual.offset
    result.select(full_plan)
    return result


def replace_cache(actual, reference, layers, components=(0, 1)):
    if actual.offset != reference.offset:
        raise ValueError("Cache offsets differ")
    result = actual.branch()
    for i in layers:
        for component in components:
            result.cache[i][component].copy_(reference.cache[i][component])
    return result


def head_cache_errors(actual, local, full, narrow):
    output = {}
    for layer in actual.cache:
        a, l, f = (s.cache[layer][1].double() for s in (actual, local, full))
        values = {}
        for label, heads in zip(("active", "paused"), narrow[layer]):
            if heads.numel() == 0:
                continue
            aa, ll, ff = (x.index_select(1, heads).flatten() for x in (a, l, f))
            u, v = aa-ll, ll-ff
            un, vn, fn = u.norm(), v.norm(), ff.norm().clamp_min(1e-12)
            cross = torch.dot(u, v)
            values[label] = {
                "local": float(un/fn), "upstream": float(vn/fn), "total": float((aa-ff).norm()/fn),
                "cross_term": float(2*cross/fn.square()),
                "cosine": float(cross/(un*vn)) if un*vn > 1e-24 else None,
            }
        output[str(layer)] = values
    return output
