"""Multi-scale deformable attention sampling in plain PyTorch: ms_deform_attn_core_pytorch of Deformable DETR (the
authors' reference implementation, models/ops/functions/ms_deform_attn_func.py), which replaces their CUDA op
(MultiScaleDeformableAttention: the same bilinear sampling with zeros outside, in a different summation order).
Run in float32 as the authors' op (it dispatches float / double only), the output cast back to the input dtype."""
import torch
import torch.nn.functional as F


def ms_deform_attn(value, spatial_shapes, sampling_locations, attention_weights):
    """value (N, S, M, D), spatial_shapes [(H, W)] * L, sampling_locations (N, Lq, M, L, P, 2) in [0, 1],
    attention_weights (N, Lq, M, L, P) -> (N, Lq, M * D)."""
    dtype = value.dtype
    with torch.autocast(value.device.type, enabled=False):
        value, sampling_locations, attention_weights = value.float(), sampling_locations.float(), attention_weights.float()
        n, _, m, d = value.shape
        _, lq, _, lv, p, _ = sampling_locations.shape
        value_list = value.split([h * w for h, w in spatial_shapes], dim=1)
        grids = 2 * sampling_locations - 1
        sampled = []
        for lid, (h, w) in enumerate(spatial_shapes):
            v = value_list[lid].flatten(2).transpose(1, 2).reshape(n * m, d, h, w)
            g = grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
            sampled.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
        attn = attention_weights.transpose(1, 2).reshape(n * m, 1, lq, lv * p)
        out = (torch.stack(sampled, dim=-2).flatten(-2) * attn).sum(-1).view(n, m * d, lq)
        return out.transpose(1, 2).contiguous().to(dtype)
