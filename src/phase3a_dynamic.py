"""Fixed experimental width schedules over a dense original-index Mamba2 cache."""
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn.functional as F
from causal_conv1d import causal_conv1d_update
from einops import repeat
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from mamba_ssm.utils.generation import InferenceParams

from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from mamba2_permutation_utils import make_head_index


class Heads(NamedTuple):
    active: torch.Tensor
    inactive: torch.Tensor


class ScheduledMixer(ElasticMamba2HeadBlock):
    """Keeps full convolution history and stores SSM states in native head order."""

    def policy_step(self, hidden, conv, state, heads, policy):
        if heads.inactive.numel() == 0:
            return Mamba2.step(self, hidden, conv, state)[0]
        if policy == "freeze":
            return self.step(hidden, conv, state, heads.active)
        self._validate_cache(hidden, conv, state)
        z, x, b, c, dt, features = self._project(hidden, self._all_heads)
        raw = torch.cat((x, b, c), dim=-1)[:, 0].contiguous()
        convolved = causal_conv1d_update(
            raw, conv, self.conv1d.weight[:, 0].contiguous(), self.conv1d.bias, self.activation,
        )
        x, b, c = convolved.split(
            (self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state), dim=-1,
        )

        def update(selection):
            selected = state.index_select(1, selection).contiguous()
            selected_x = x.index_select(-1, make_head_index(selection, self.headdim))
            y = selective_state_update(
                selected, selected_x.reshape_as(selected[..., 0]),
                repeat(dt[:, 0, selection], "b h -> b h p", p=self.headdim).contiguous(),
                repeat(-self.A_log[selection].float().exp(), "h -> h p n", p=self.headdim, n=self.d_state),
                self._bc(b, selection), self._bc(c, selection),
                repeat(self.D[selection], "h -> h p", p=self.headdim).contiguous(),
                z=None, dt_bias=repeat(self.dt_bias[selection], "h -> h p", p=self.headdim).contiguous(),
                dt_softplus=True,
            )
            state.index_copy_(1, selection, selected)
            return y

        y = update(heads.active)
        if policy == "shadow":
            update(heads.inactive)
        elif policy == "decay":
            inactive = heads.inactive
            delta = F.softplus(dt[:, 0, inactive].float() + self.dt_bias[inactive].float())
            alpha = torch.exp(delta * -self.A_log[inactive].float().exp())
            state.index_copy_(1, inactive, state.index_select(1, inactive) * alpha[..., None, None])
        else:
            raise ValueError(f"Unknown narrow policy {policy}")
        features = make_head_index(heads.active, self.headdim)
        return self._finish(y.reshape(hidden.shape[0], 1, -1), z.index_select(-1, features), features)

    def forward(self, hidden, *, inference_params=None, **kwargs):
        session = getattr(inference_params, "width_session", None)
        if session is None:
            return super().forward(hidden, inference_params=inference_params, **kwargs)
        heads = session.plan[self.layer_idx]
        if session.trace is not None:
            session.trace[self.layer_idx].append(hidden.detach().clone())
        if inference_params.seqlen_offset == 0:
            return super().forward(
                hidden, inference_params=inference_params, active_head_indices=heads.active, **kwargs,
            )
        return self.policy_step(
            hidden, *inference_params.key_value_memory_dict[self.layer_idx], heads, session.policy,
        )


def attach_schedule(model):
    for layer in model.backbone.layers:
        layer.mixer = ScheduledMixer(layer.mixer).eval()
    return model


def make_plan(model, selected=None):
    selected = selected or {}
    plan = {}
    for i, layer in enumerate(model.backbone.layers):
        mixer = layer.mixer
        all_heads = tuple(range(mixer.nheads))
        active = tuple(selected.get(i, all_heads))
        if not active or active != tuple(sorted(set(active))) or active[0] < 0 or active[-1] >= mixer.nheads:
            raise ValueError(f"Invalid head selection for layer {i}: {active}")
        inactive = sorted(set(all_heads) - set(active))
        device = mixer.in_proj.weight.device
        plan[i] = Heads(
            mixer._all_heads if not inactive else torch.tensor(active, device=device, dtype=torch.long),
            torch.tensor(inactive, device=device, dtype=torch.long),
        )
    if not set(selected).issubset(plan):
        raise ValueError("Unknown layer in width plan")
    return plan


@dataclass
class Session:
    """Each branch owns its own cache and token offset. Plans are immutable by convention."""

    capacity: int
    plan: dict
    policy: str = "freeze"
    params: InferenceParams = field(init=False, repr=False)
    trace: dict | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.reset()

    @property
    def cache(self):
        return self.params.key_value_memory_dict

    @property
    def offset(self):
        return self.params.seqlen_offset

    def reset(self):
        self.params = InferenceParams(max_seqlen=self.capacity, max_batch_size=1)
        self.params.width_session = self
        self.trace = None

    def branch(self):
        other = Session(self.capacity, self.plan, self.policy)
        other.params.seqlen_offset = self.offset
        other.params.key_value_memory_dict = {
            i: (conv.clone(), state.clone()) for i, (conv, state) in self.cache.items()
        }
        return other

    def select(self, plan, policy="freeze", *, zero_reactivated=False):
        if policy not in {"freeze", "decay", "shadow"}:
            raise ValueError(f"Unknown policy {policy}")
        if zero_reactivated:
            for i, (_, state) in self.cache.items():
                inactive = self.plan[i].inactive
                reactivated = inactive[torch.isin(inactive, plan[i].active)]
                state.index_fill_(1, reactivated, 0)
        self.plan = plan
        self.policy = policy

    def record(self):
        self.trace = {i: [] for i in self.plan}
        return self.trace

    def feed(self, model, ids, *, last_only=True):
        length = ids.shape[-1]
        if ids.ndim != 2 or ids.shape[0] != 1 or not length or self.offset + length > self.capacity:
            raise ValueError("Invalid batch, input length, or cache capacity")
        if self.offset and length != 1:
            raise ValueError("Incremental decode requires one token")
        output = model(ids, inference_params=self.params, num_last_tokens=1 if last_only else 0).logits
        self.params.seqlen_offset += length
        return output


def replay_local(model, checkpoint, histories):
    """Replay frozen, per-layer mixer inputs. Local outputs never feed other layers."""
    local = checkpoint.branch()
    for i, layer in enumerate(model.backbone.layers):
        conv, state = local.cache[i]
        for hidden in histories[i]:
            Mamba2.step(layer.mixer, hidden, conv, state)
    local.params.seqlen_offset += len(histories[0])
    return local


def restore(actual, source, narrow, mode):
    if actual.offset != source.offset:
        raise ValueError("Oracle cache offset mismatch")
    result = actual.branch()
    for i, (conv, state) in result.cache.items():
        new_conv, new_state = source.cache[i]
        if mode in {"all", "conv", "missing"}:
            conv.copy_(new_conv)
        if mode in {"all", "ssm"}:
            state.copy_(new_state)
        elif mode == "missing":
            inactive = narrow[i].inactive
            state.index_copy_(1, inactive, new_state.index_select(1, inactive))
    return result


def state_bytes(session):
    return sum(x.numel() * x.element_size() for states in session.cache.values() for x in states)
