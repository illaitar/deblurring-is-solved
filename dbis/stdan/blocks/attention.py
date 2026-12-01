"""The two flow-guided deformable attention blocks of STDAN (models/submodules.py, models/ops/modules/ms_deform_attn.py):
MMA (DeformableAttnBlock: every frame of the 3 attends to all 3) and MSA (DeformableAttnBlock_FUSION: the centre frame
attends to all 3 and the result is fused). The 3 frames are the 3 "levels" of the deformable attention; the learned
offsets are added to the motion of the motion branch, so the sampling follows the estimated flow."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import warp, warp_masked
from .msda import ms_deform_attn


def reference_points(hw, n_query_levels, device):
    """get_reference_points with valid ratios 1: pixel centres in [0, 1], (1, n_query_levels * h * w, 1, 2)."""
    h, w = hw
    ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, h - 0.5, h, dtype=torch.float32, device=device),
                                  torch.linspace(0.5, w - 0.5, w, dtype=torch.float32, device=device), indexing="ij")
    ref = torch.stack((ref_x.reshape(-1)[None] / w, ref_y.reshape(-1)[None] / h), -1)
    return torch.cat([ref] * n_query_levels, 1)[:, :, None]


class MSDeformAttn(nn.Module):
    """Deformable attention with conv projections (3x3) and flow-guided offsets. fusion=False (MMA): queries of all
    3 frames; fusion=True (MSA, MSDeformAttn_Fusion): one query map from the 3 frames concatenated, for the centre.
    fast (dbisf, set by the network): the sampling as one Triton kernel (blocks/msda_triton.py)."""
    fast = False

    def __init__(self, d_model=128, n_levels=3, n_heads=4, n_points=12, fusion=False):
        super().__init__()
        self.d_model, self.n_levels, self.n_heads, self.n_points, self.fusion = d_model, n_levels, n_heads, n_points, fusion
        cin = n_levels * d_model if fusion else d_model
        self.sampling_offsets = nn.Conv2d(cin, n_heads * n_levels * n_points * 2, 3, padding=1)
        self.attention_weights = nn.Conv2d(cin, n_heads * n_levels * n_points, 3, padding=1)
        self.value_proj = nn.Conv2d(d_model, d_model, 3, padding=1)
        self.output_proj = nn.Conv2d(d_model, d_model, 3, padding=1)

    def flow_offsets(self, ff, fb):
        """The flow (pixels) added to the offsets, (b, n_query_frames * h * w, 1, n_levels, 1, 2)."""
        b, _, c, h, w = ff.shape
        if self.fusion:                       # the centre frame looks back (1 -> 0), at itself, forward (1 -> 2)
            st = torch.stack([fb[:, 0], torch.zeros_like(ff[:, 1]), ff[:, 1]], dim=2)      # (b, 2, 3, h, w)
            return st.reshape(b, 2, self.n_levels, h * w).permute(0, 3, 2, 1)[:, :, None, :, None, :]
        f01, f12 = ff[:, 0], ff[:, 1]
        f02 = f01 + warp_masked(f12, f01)
        b10, b21 = fb[:, 0], fb[:, 1]
        b20 = b21 + warp_masked(b10, b21)
        t = [x.permute(0, 2, 3, 1).reshape(b, -1, c) for x in (f01, f12, f02, b10, b21, b20)]
        f01, f12, f02, b10, b21, b20 = t
        z = torch.zeros_like(f01)
        rows = [torch.stack(r, dim=2) for r in ([z, f01, f02], [b10, z, f12], [b20, b21, z])]   # query frame 0, 1, 2
        return torch.cat(rows, dim=1)[:, :, None, :, None, :]

    def forward(self, query, value, ff, fb):
        bs, t, c, h, w = query.shape
        value = self.value_proj(value.reshape(bs * t, c, h, w)).reshape(bs, t, c, h, w)
        if self.fusion:
            q = query.reshape(bs, t * c, h, w)
            off = self.sampling_offsets(q).reshape(bs, -1, h, w).flatten(2).transpose(1, 2)
            att = self.attention_weights(q).reshape(bs, -1, h, w).flatten(2).transpose(1, 2)
            lq = h * w
        else:
            q = query.reshape(bs * t, c, h, w)
            off = self.sampling_offsets(q).reshape(bs, t, -1, h, w).flatten(3).transpose(2, 3)
            att = self.attention_weights(q).reshape(bs, t, -1, h, w).flatten(3).transpose(2, 3)
            lq = t * h * w
        value = value.flatten(3).transpose(2, 3).reshape(bs, -1, self.n_heads, c // self.n_heads)
        off = off.reshape(bs, lq, self.n_heads, self.n_levels, self.n_points, 2) + self.flow_offsets(ff, fb)
        att = F.softmax(att.reshape(bs, lq, self.n_heads, self.n_levels * self.n_points), -1)
        att = att.reshape(bs, lq, self.n_heads, self.n_levels, self.n_points)
        ref = reference_points((h, w), 1 if self.fusion else t, query.device)
        norm = torch.tensor([w, h], dtype=torch.long, device=query.device)
        loc = ref[:, :, None, :, None, :] + off / norm
        if self.fast:
            from .msda_triton import ms_deform_attn_fast
            out = ms_deform_attn_fast(value, [(h, w)] * self.n_levels, loc, att)
        else:
            out = ms_deform_attn(value, [(h, w)] * self.n_levels, loc, att)
        if self.fusion:
            out = out.reshape(bs, h, w, c).permute(0, 3, 1, 2)
        else:
            out = out.view(bs, t, h * w, c).transpose(2, 3).contiguous().view(bs * t, c, h, w)
        return self.output_proj(out)


class DeformableAttnBlock(nn.Module):
    """MMA (fusion=False) and MSA (fusion=True): queries from the 3 features (neighbours warped to the centre) and the
    motion, values from the 3 features, deformable attention, conv, residual, a dilated feed-forward on the result and
    the input features; MSA ends with a 1x1 conv + LeakyReLU and returns the centre frame only."""

    def __init__(self, n_heads=4, n_levels=3, n_points=12, d_model=128, fusion=False):
        super().__init__()
        self.fusion = fusion
        self.defor_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points, fusion)
        self.feed_forward = nn.Conv2d(d_model, d_model, 3, padding=1)
        self.emb_qk = nn.Conv2d(3 * d_model + (4 if fusion else 8), 3 * d_model, 3, padding=1)
        self.emb_v = nn.Conv2d(3 * d_model, 3 * d_model, 3, padding=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.feedforward = nn.Sequential(nn.Conv2d(2 * d_model, d_model, 3, padding=2, dilation=2),
                                         nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(d_model, d_model, 3, padding=1))
        if fusion:
            self.fusion = nn.Sequential(nn.Conv2d(d_model, d_model, 1), nn.LeakyReLU(0.1, inplace=True))

    def forward(self, frame, srcframe, ff, fb):
        b, t, c, h, w = frame.shape
        w01 = warp(frame[:, 0], fb[:, 0])
        w21 = warp(frame[:, 2], ff[:, 1])
        motion = [ff[:, 1], fb[:, 0]] if isinstance(self.fusion, nn.Module) else [ff.reshape(b, -1, h, w),
                                                                                   fb.reshape(b, -1, h, w)]
        q = self.act(self.emb_qk(torch.cat([w01, frame[:, 1], w21, *motion], 1))).reshape(b, t, c, h, w)
        v = self.act(self.emb_v(frame.reshape(b, t * c, h, w)).reshape(b, t, c, h, w))
        out = self.feed_forward(self.defor_attn(q, v, ff, fb))
        if isinstance(self.fusion, nn.Module):
            out = out.reshape(b, c, h, w) + frame[:, 1]
            out = out + self.feedforward(torch.cat([out, srcframe[:, 1]], 1))
            return self.fusion(out)
        out = out.reshape(b, t, c, h, w) + frame
        x = torch.cat([out.reshape(b * t, c, h, w), srcframe.reshape(b * t, c, h, w)], 1)
        return (out.reshape(b * t, c, h, w) + self.feedforward(x)).reshape(b, t, c, h, w)
