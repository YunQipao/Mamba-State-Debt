"""Packed Mamba2 projections and compact caches for fixed experimental widths."""
import torch
from torch import nn
from torch.nn import functional as F
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from mamba2_permutation_utils import get_mamba2_layout, make_head_index
from phase3a_dynamic import Session
from phase3b0_block import BlockMixer


class PackedMixer(nn.Module):
    """One prepacked tier, with active heads ordered by original group/head."""

    def __init__(self, mixer, heads, keep_conv_history):
        super().__init__()
        layout = get_mamba2_layout(mixer)
        if layout["d_mlp"] or mixer.D_has_hdim or mixer.process_group is not None:
            raise ValueError("Packed path requires the tested single-device Mamba2 layout")
        if tuple(mixer.dt_limit) != (0., float("inf")):
            raise ValueError("Packed step requires the native dt limits")
        heads = tuple(heads)
        if not heads or tuple(sorted(set(heads))) != heads or not 0 <= heads[0] <= heads[-1] < mixer.nheads:
            raise ValueError("Invalid packed head order")
        self.groups = mixer.ngroups
        per_group = mixer.nheads // self.groups
        counts = [sum(h//per_group == g for h in heads) for g in range(self.groups)]
        if min(counts) == 0 or len(set(counts)) != 1:
            raise ValueError("Each original B/C group must retain the same nonzero number of heads")
        self.headdim, self.d_state, self.d_conv = mixer.headdim, mixer.d_state, mixer.d_conv
        self.nheads, self.width = len(heads), len(heads)*mixer.headdim
        self.bc = self.groups*self.d_state
        self.activation, self.chunk_size = mixer.activation, mixer.chunk_size
        self.norm_before_gate = mixer.norm_before_gate
        self.eps = mixer.norm.eps if mixer.rmsnorm else None
        device = mixer.in_proj.weight.device
        inactive = tuple(h for h in range(mixer.nheads) if h not in heads)
        conv_heads = heads + inactive if keep_conv_history else heads
        self.conv_width = len(conv_heads)*self.headdim
        head_ids = torch.tensor(heads, device=device, dtype=torch.long)
        features = make_head_index(head_ids, self.headdim)
        conv_features = make_head_index(torch.tensor(conv_heads, device=device), self.headdim)
        bc_channels = torch.arange(mixer.d_ssm, mixer.d_ssm+2*self.bc, device=device)
        conv_ids = torch.cat((conv_features, bc_channels))
        in_rows = torch.cat((features + layout['in_proj']['z'][0],
                             conv_features + layout['in_proj']['x'][0],
                             torch.arange(*layout['in_proj']['B'], device=device),
                             torch.arange(*layout['in_proj']['C'], device=device),
                             head_ids + layout['in_proj']['dt'][0]))
        def select(tensor, dim, index):
            return None if tensor is None else tensor.detach().index_select(dim, index).contiguous()

        for name, tensor in {
            'head_ids': head_ids, 'conv_ids': conv_ids,
            'in_weight': select(mixer.in_proj.weight, 0, in_rows),
            'in_bias': select(mixer.in_proj.bias, 0, in_rows),
            'conv_weight': select(mixer.conv1d.weight[:, 0], 0, conv_ids),
            'conv_bias': select(mixer.conv1d.bias, 0, conv_ids),
            'out_weight': select(mixer.out_proj.weight, 1, features),
            'out_bias': mixer.out_proj.bias,
            'norm_weight': select(mixer.norm.weight if mixer.rmsnorm else None, 0, features),
            'A': -select(mixer.A_log, 0, head_ids).float().exp(),
            'D': select(mixer.D, 0, head_ids),
            'dt_bias': select(mixer.dt_bias, 0, head_ids),
        }.items():
            self.register_buffer(name, tensor, persistent=False)

    def _readout(self, y, z):
        if self.norm_weight is None:
            y = y*F.silu(z)
        else:
            y = rmsnorm_fn(y, self.norm_weight, None, z=z, eps=self.eps,
                           group_size=self.width//self.groups, norm_before_gate=self.norm_before_gate)
        return F.linear(y, self.out_weight, self.out_bias)

    def _project(self, hidden):
        return F.linear(hidden, self.in_weight, self.in_bias).split(
            (self.width, self.conv_width+2*self.bc, self.nheads), dim=-1)

    def _split_conv(self, convolved):
        x, b, c = convolved.split((self.conv_width, self.bc, self.bc), dim=-1)
        return (x[..., :self.width].reshape(*x.shape[:-1], self.nheads, self.headdim),
                b.reshape(*b.shape[:-1], self.groups, self.d_state),
                c.reshape(*c.shape[:-1], self.groups, self.d_state))

    def allocate(self, hidden):
        batch = hidden.shape[0]
        return (hidden.new_zeros(batch, self.conv_width+2*self.bc, self.d_conv),
                hidden.new_zeros(batch, self.nheads, self.headdim, self.d_state))

    def prefill(self, hidden, conv, state):
        z, raw, dt = self._project(hidden)
        raw = raw.transpose(1, 2).contiguous()
        conv.copy_(F.pad(raw, (self.d_conv-raw.shape[-1], 0)))
        sequence = causal_conv1d_fn(raw, self.conv_weight, self.conv_bias,
                                    activation=self.activation).transpose(1, 2)
        x, b, c = self._split_conv(sequence)
        y, end = mamba_chunk_scan_combined(x.contiguous(), dt.contiguous(), self.A,
                                           b.contiguous(), c.contiguous(), chunk_size=self.chunk_size,
                                           D=self.D, dt_bias=self.dt_bias, dt_softplus=True,
                                           return_final_states=True)
        state.copy_(end)
        return self._readout(y.flatten(-2), z)

    def step(self, hidden, conv, state):
        z, raw, dt = self._project(hidden[:, 0])
        values = causal_conv1d_update(raw, conv, self.conv_weight, self.conv_bias, self.activation)
        x, b, c = self._split_conv(values)
        y = selective_state_update(state, x, dt.unsqueeze(-1).expand(-1,-1,self.headdim),
                                    self.A[:, None, None].expand(-1,self.headdim,self.d_state), b, c,
                                    self.D[:, None].expand(-1,self.headdim),
                                    dt_bias=self.dt_bias[:, None].expand(-1,self.headdim), dt_softplus=True)
        return self._readout(y.flatten(-2), z).unsqueeze(1)


class PackedSession(Session):
    def branch(self):
        result = PackedSession(self.capacity, self.plan)
        result.params.seqlen_offset = self.offset
        result.params.key_value_memory_dict = {i:(conv.clone(), state.clone()) for i,(conv,state) in self.cache.items()}
        return result


class PackedHost(BlockMixer):
    def __init__(self, mixer):
        super().__init__(mixer)
        self.packed = None

    def forward(self, hidden, *, inference_params=None, **kwargs):
        session = getattr(inference_params, 'width_session', None)
        if not isinstance(session, PackedSession):
            return super().forward(hidden, inference_params=inference_params, **kwargs)
        if self.packed is None:
            raise ValueError('Bind a fixed packed tier before creating the session')
        if session.trace is not None:
            session.trace[self.layer_idx].append(hidden.detach().clone())
        if session.offset == 0:
            cache = session.cache[self.layer_idx] = self.packed.allocate(hidden)
            return self.packed.prefill(hidden, *cache)
        return self.packed.step(hidden, *session.cache[self.layer_idx])


def attach(model):
    for layer in model.backbone.layers:
        layer.mixer.chunk_size = 256
        layer.mixer = PackedHost(layer.mixer).eval()


def pack_model(model, selection, keep_conv_history=False):
    for i, layer in enumerate(model.backbone.layers):
        mixer = layer.mixer
        mixer.packed = PackedMixer(mixer, selection.get(i, range(mixer.nheads)), keep_conv_history)


def narrow_cache(model, full):
    narrow = PackedSession(full.capacity, full.plan)
    narrow.params.seqlen_offset = full.offset
    for i, layer in enumerate(model.backbone.layers):
        tier = layer.mixer.packed
        conv, state = full.cache[i]
        narrow.cache[i] = (conv.index_select(1, tier.conv_ids), state.index_select(1, tier.head_ids))
    return narrow


def widen_cache(model, full, narrow):
    """Overlay active tensors, retaining dormant entries from the old full cache."""
    for i, layer in enumerate(model.backbone.layers):
        tier = layer.mixer.packed
        conv, state = full.cache[i]
        conv.index_copy_(1, tier.conv_ids, narrow.cache[i][0])
        state.index_copy_(1, tier.head_ids, narrow.cache[i][1])
    full.params.seqlen_offset = narrow.offset
    return full


def buffer_bytes(model):
    buffers = []
    for layer in model.backbone.layers:
        packed = layer.mixer.packed
        if packed is not None:
            buffers.extend(t for t in packed.buffers() if t is not packed.out_bias)
    return sum(b.numel()*b.element_size() for b in buffers)
