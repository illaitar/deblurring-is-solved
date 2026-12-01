"""Feature alignment of TSRNN_BT1: ShiftWarp in the authors' fast "exact" mode (models/shift_ops.py,
_shiftwarp_fast_forward, the mode of the released tsrnn_bt1_exact_ft.pth), and the zero-padded translation."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import lrelu

MAX_SHIFT = 32


def translate(feat, shift_px):
    """feat (B, C, H, W), shift_px (B, 2) in feature pixels (+x right, +y down); zero padding (shift_ops.translate)."""
    B, _, H, W = feat.shape
    ly = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=feat.dtype)
    lx = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=feat.dtype)
    gy, gx = torch.meshgrid(ly, lx, indexing="ij")
    grid0 = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    sx = (shift_px[:, 0].to(dtype=feat.dtype) * 2.0 / max(W - 1, 1)).view(B, 1, 1)
    sy = (shift_px[:, 1].to(dtype=feat.dtype) * 2.0 / max(H - 1, 1)).view(B, 1, 1)
    grid = torch.stack([grid0[..., 0] - sx, grid0[..., 1] - sy], dim=-1)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class ShiftWarp(nn.Module):
    """Shift by the rounded displacement dp / scale (the authors' exact mode: dp / scale plus the fixed residual
    round(s) - s) plus a learned sub-pixel correction 0.5 tanh(MLP(dp)), one bilinear grid_sample."""

    def __init__(self, scale, P=4):
        super().__init__()
        self.scale = scale
        self.subpix = nn.Sequential(nn.Linear(P, 16, bias=True), lrelu(), nn.Linear(16, 2, bias=True))

    def forward(self, feat, dp):
        s = (dp[:, :2] / float(self.scale)).clamp(-MAX_SHIFT, MAX_SHIFT)
        s = s + (torch.round(s).detach() - s.detach())
        delta = 0.5 * torch.tanh(self.subpix(dp))
        return translate(feat, s + delta)
