"""The non-local attention of CDVD-TSPNL (basicsr/archs/global_attention.py globalAttention): 8x8 patches of q, k, v
of every frame of the clip, one head, softmax over all patches of all frames, folded back, a 3x3 conv, plus the input."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalAttention(nn.Module):
    def __init__(self, num_feat=64, patch_size=8, stride_q=8, stride_kv=8, heads=1):
        super().__init__()
        self.heads, self.num_feat, self.patch_size = heads, num_feat, patch_size
        self.stride_q, self.stride_kv = stride_q, stride_kv
        self.to_q = nn.Conv2d(num_feat, num_feat, 3, 1, 1, groups=num_feat)
        self.to_k = nn.Conv2d(num_feat, num_feat, 3, 1, 1, groups=num_feat)
        self.to_v = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

    def forward(self, x):
        b, t, c, h, w = x.shape
        H, D = self.heads, self.patch_size * self.patch_size * self.num_feat
        d = D // H
        n_q = (((h - self.patch_size) // self.stride_q) + 1) * (((w - self.patch_size) // self.stride_q) + 1)
        n_kv = (((h - self.patch_size) // self.stride_kv) + 1) * (((w - self.patch_size) // self.stride_kv) + 1)
        q = self.to_q(x.contiguous().view(-1, c, h, w))
        k = self.to_k(x.contiguous().view(-1, c, h, w))
        v = self.to_v(x.contiguous().view(-1, c, h, w))
        uq = F.unfold(q, kernel_size=self.patch_size, padding=0, stride=self.stride_q).view(b, t, H, d, n_q)
        uk = F.unfold(k, kernel_size=self.patch_size, padding=0, stride=self.stride_kv).view(b, t, H, d, n_kv)
        uv = F.unfold(v, kernel_size=self.patch_size, padding=0, stride=self.stride_kv).view(b, t, H, d, n_kv)
        uq = uq.permute(0, 2, 3, 1, 4).contiguous().view(b, H, d, t * n_q)
        uk = uk.permute(0, 2, 3, 1, 4).contiguous().view(b, H, d, t * n_kv)
        uv = uv.permute(0, 2, 3, 1, 4).contiguous().view(b, H, d, t * n_kv)
        attn = torch.matmul(uq.transpose(2, 3), uk)
        attn = attn * (d ** (-0.5))
        attn = F.softmax(attn, dim=-1)
        ax = torch.matmul(attn, uv.transpose(2, 3)).view(b, H, t, n_q, d)
        ax = ax.permute(0, 2, 1, 4, 3).contiguous().view(b * t, D, n_q)
        feat = F.fold(ax, (h, w), self.patch_size, padding=0, stride=self.stride_q)
        out = self.conv(feat).view(x.shape)
        out += x
        return out
