"""Existing recurrence policies for isolated interface checks only.

alpha and innovation must already be available; computing them is not free.
No estimator, controller, width schedule or counterfactual decomposition.
"""
from dataclasses import dataclass,field
import torch

def apply_policy(old,alpha,innovation,active,policy):
    """S'=alpha*S+innovation; inactive entries follow the named known rule.

    Conv is deliberately outside this function and must be maintained or
    replayed by its owner. Zero means explicit missing-state reset at restore.
    """
    candidate=alpha*old+innovation
    mask=active.reshape(1,-1,1,1)
    if policy=='shadow': return candidate
    if policy=='freeze': replacement=old
    elif policy=='zero': replacement=torch.zeros_like(old)
    elif policy=='decay_only': replacement=alpha*old
    else: raise ValueError(policy)
    return torch.where(mask,candidate,replacement)

@dataclass
class FixedReplay:
    """High-cost checkpoint + recorded local hidden-input replay reference.

    Uses native mixer.step, including full projection, conv, state and output.
    It is not ReplaySSM output-only serving and claims no acceleration.
    """
    conv: torch.Tensor
    ssm: torch.Tensor
    buffer: list=field(default_factory=list)
    @classmethod
    def checkpoint(cls,conv,ssm): return cls(conv.clone(),ssm.clone())
    def append(self,hidden): self.buffer.append(hidden.detach().clone())
    @property
    def payload_bytes(self): return sum(x.numel()*x.element_size() for x in [self.conv,self.ssm,*self.buffer])
    @torch.no_grad()
    def restore(self,native_mixer):
        conv,ssm=self.conv.clone(),self.ssm.clone()
        for hidden in self.buffer: native_mixer.step(hidden,conv,ssm)
        return conv,ssm
