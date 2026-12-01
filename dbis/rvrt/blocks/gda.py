"""Guided deformable attention of RVRT (models/op/deform_attn.py + the CUDA op deform_attn_cuda_pt110.cpp) in plain
PyTorch. The authors' op samples k and v of every clip frame at 3x3 deformed positions with the bilinear sampling of
modulated DCN (mask of ones, zero outside the frame) and attends over the clip_size * 9 samples. Here the sampling is
F.grid_sample (bilinear, zeros, align_corners=True), which gives the same values up to float rounding."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import FROM_LAST, TO_LAST, Mlp, Permute


def deform_attn(q, kv, offset, kernel_h, kernel_w, padding, attn_head, deform_group, clip_size):
    """q (B, 1, C, h, w), kv (B // clip, clip, 2C, h, w), offset (B, clip * dg * kh * kw * 2, h, w) -> (B, C, h, w).
    Stride and dilation 1. Output b reads, for clip slot n, the kv frame (b // clip, (n + b) % clip)."""
    B = q.size(0)
    _, _, kvc, h, w = kv.shape
    c = kvc // 2
    d = c // attn_head
    k = kernel_h * kernel_w
    area = h * w
    cpg = kvc // deform_group
    kv_flat = kv.flatten(0, 1)
    off = offset.view(B, clip_size, deform_group, k, 2, h, w)
    dev, dt = q.device, offset.dtype
    ys = torch.arange(h, device=dev, dtype=dt).view(1, 1, h, 1)
    xs = torch.arange(w, device=dev, dtype=dt).view(1, 1, 1, w)
    ki = torch.arange(kernel_h, device=dev).repeat_interleave(kernel_w).to(dt).view(k, 1, 1)
    kj = torch.arange(kernel_w, device=dev).repeat(kernel_h).to(dt).view(k, 1, 1)
    cols = []
    for n in range(clip_size):
        src = torch.tensor([(b // clip_size) * clip_size + (n + b) % clip_size for b in range(B)], device=dev)
        img = kv_flat[src].reshape(B * deform_group, cpg, h, w)
        o = off[:, n]                                                   # B, dg, k, 2, h, w
        h_im = (ys - padding + ki) + o[:, :, :, 0]                      # B, dg, k, h, w
        w_im = (xs - padding + kj) + o[:, :, :, 1]
        gx = 2.0 * w_im / max(w - 1, 1) - 1.0
        gy = 2.0 * h_im / max(h - 1, 1) - 1.0
        grid = torch.stack((gx, gy), -1).reshape(B * deform_group, k * h, w, 2)
        s = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        cols.append(s.view(B, 2, attn_head, d, k, area))
    col = torch.stack(cols, 1)                                          # B, clip, 2, heads, d, k, area
    col = col.permute(2, 0, 3, 6, 4, 1, 5).flatten(5)                   # 2, B, heads, area, d, clip*k
    qs = q.view(B, attn_head, d, area).permute(0, 1, 3, 2).unsqueeze(3) * (d ** -0.5)   # B, heads, area, 1, d
    attn = torch.matmul(qs, col[0]).softmax(-1)                         # B, heads, area, 1, clip*k
    out = torch.matmul(attn, col[1].transpose(3, 4))                    # B, heads, area, 1, d
    return out.transpose(2, 4).reshape(B, c, h, w)


class GuidedDeformAttnPack(nn.Module):
    """forward(q, k, v (b, t, C, h, w), v_prop_warped [2 x (b, t, C, h, w)], flows [2 x (b, t, 2, h, w)],
    return_updateflow) as the authors' GuidedDeformAttnPack (network_rvrt.py)."""

    def __init__(self, in_channels, out_channels, attention_window=(3, 3), deformable_groups=12, attention_heads=12,
                 clip_size=1, max_residue_magnitude=10):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_h, self.kernel_w = attention_window
        self.attn_size = self.kernel_h * self.kernel_w
        self.deformable_groups = deformable_groups
        self.attention_heads = attention_heads
        self.clip_size = clip_size
        self.padding = self.kernel_h // 2
        self.max_residue_magnitude = max_residue_magnitude
        self.conv_offset = nn.Sequential(
            nn.Conv3d(in_channels * (1 + clip_size) + clip_size * 2, 64, kernel_size=(1, 1, 1), padding=(0, 0, 0)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(64, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(64, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(64, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(64, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(64, clip_size * deformable_groups * self.attn_size * 2, kernel_size=(1, 1, 1),
                      padding=(0, 0, 0)))
        self.proj_channels = int(in_channels * 2)
        pc = self.proj_channels

        def lin(i, o):
            return nn.Sequential(Permute(*TO_LAST), nn.Linear(i, o), Permute(*FROM_LAST))
        self.proj_q = lin(in_channels, pc)
        self.proj_k = lin(in_channels, pc)
        self.proj_v = lin(in_channels, pc)
        self.proj = lin(pc, in_channels)
        self.mlp = nn.Sequential(Permute(*TO_LAST), Mlp(in_channels, in_channels * 2, in_channels),
                                 Permute(*FROM_LAST))

    def forward(self, q, k, v, v_prop_warped, flows, return_updateflow):
        offset1, offset2 = torch.chunk(self.max_residue_magnitude * torch.tanh(
            self.conv_offset(torch.cat([q] + v_prop_warped + flows, 2).transpose(1, 2)).transpose(1, 2)), 2, dim=2)
        offset1 = offset1 + flows[0].flip(2).repeat(1, 1, offset1.size(2) // 2, 1, 1)
        offset2 = offset2 + flows[1].flip(2).repeat(1, 1, offset2.size(2) // 2, 1, 1)
        offset = torch.cat([offset1, offset2], dim=2).flatten(0, 1)
        b, t, c, h, w = offset1.shape
        q = self.proj_q(q).reshape(b * t, 1, self.proj_channels, h, w)
        kv = torch.cat([self.proj_k(k), self.proj_v(v)], 2).contiguous()
        v = deform_attn(q, kv, offset, self.kernel_h, self.kernel_w, self.padding, self.attention_heads,
                        self.deformable_groups, self.clip_size).view(b, t, self.proj_channels, h, w)
        v = self.proj(v)
        v = v + self.mlp(v)
        if return_updateflow:
            return (v, offset1.view(b, t, c // 2, 2, h, w).mean(2).flip(2),
                    offset2.view(b, t, c // 2, 2, h, w).mean(2).flip(2))
        return v
