"""Reviewed Phase13 grad*weight score; calibration only, no test gradients."""
import torch
import torch.nn.functional as F
from mamba2_permutation_utils import get_mamba2_layout

def _score_rows_by_head(weight, grad, nheads, headdim):
    return (weight.float() * grad.float()).abs().reshape(nheads, headdim, -1).sum(dim=(1, 2))


def _score_vec_by_head(vector, grad, nheads, headdim=None):
    value = (vector.float() * grad.float()).abs()
    if value.numel() == nheads:
        return value
    if headdim is None:
        raise ValueError("headdim is required for channel-wise vector scoring")
    return value.reshape(nheads, headdim).sum(dim=1)


def compute_grad_weight_head_orders(model, mixer_pairs, samples, device: str):
    model.zero_grad(set_to_none=True)
    for input_ids in samples:
        batch = input_ids.unsqueeze(0).to(device)
        logits = model(batch).logits[:, :-1, :]
        labels = batch[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="mean")
        if not torch.isfinite(loss): raise RuntimeError('Non-finite calibration NLL')
        loss.backward()

    orders = []
    for _, mixer in mixer_pairs:
        layout = get_mamba2_layout(mixer)
        nheads = mixer.nheads
        headdim = mixer.headdim
        scores = torch.zeros(nheads, device=mixer.in_proj.weight.device, dtype=torch.float32)

        z_start, z_end = layout["in_proj"]["z"]
        x_start, x_end = layout["in_proj"]["x"]
        dt_start, dt_end = layout["in_proj"]["dt"]
        conv_x_start, conv_x_end = layout["conv1d"]["x"]

        scores += _score_rows_by_head(
            mixer.in_proj.weight[z_start:z_end, :],
            mixer.in_proj.weight.grad[z_start:z_end, :],
            nheads,
            headdim,
        )
        scores += _score_rows_by_head(
            mixer.in_proj.weight[x_start:x_end, :],
            mixer.in_proj.weight.grad[x_start:x_end, :],
            nheads,
            headdim,
        )
        scores += (mixer.in_proj.weight[dt_start:dt_end, :].float() * mixer.in_proj.weight.grad[dt_start:dt_end, :].float()).abs().sum(dim=1)
        if mixer.in_proj.bias is not None:
            scores += _score_vec_by_head(mixer.in_proj.bias[z_start:z_end], mixer.in_proj.bias.grad[z_start:z_end], nheads, headdim)
            scores += _score_vec_by_head(mixer.in_proj.bias[x_start:x_end], mixer.in_proj.bias.grad[x_start:x_end], nheads, headdim)
            scores += (mixer.in_proj.bias[dt_start:dt_end].float() * mixer.in_proj.bias.grad[dt_start:dt_end].float()).abs()

        scores += _score_rows_by_head(
            mixer.conv1d.weight[conv_x_start:conv_x_end, :, :],
            mixer.conv1d.weight.grad[conv_x_start:conv_x_end, :, :],
            nheads,
            headdim,
        )
        if mixer.conv1d.bias is not None:
            scores += _score_vec_by_head(mixer.conv1d.bias[conv_x_start:conv_x_end], mixer.conv1d.bias.grad[conv_x_start:conv_x_end], nheads, headdim)

        scores += _score_vec_by_head(mixer.A_log, mixer.A_log.grad, nheads)
        scores += _score_vec_by_head(mixer.dt_bias, mixer.dt_bias.grad, nheads)
        scores += _score_vec_by_head(mixer.D, mixer.D.grad, nheads, headdim if mixer.D.numel() != nheads else None)

        if getattr(mixer, "norm", None) is not None and getattr(mixer.norm, "weight", None) is not None:
            scores += _score_vec_by_head(mixer.norm.weight, mixer.norm.weight.grad, nheads, headdim)
        scores += (mixer.out_proj.weight.float() * mixer.out_proj.weight.grad.float()).abs().reshape(mixer.out_proj.weight.shape[0], nheads, headdim).sum(dim=(0, 2))

        if not torch.isfinite(scores).all() or not (scores.sum()>0): raise RuntimeError('Invalid calibration gradient score')
        orders.append(torch.argsort(scores, descending=True, stable=True))

    model.zero_grad(set_to_none=True)
    return orders


