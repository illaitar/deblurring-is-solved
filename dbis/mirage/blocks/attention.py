"""The token mixer of MIRAGE: channels split in three thirds (transposed channel attention, GatedCNNBlock, pointwise
MLP), each branch then gated by the sigmoid of the other two, and a 1x1 projection."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gated import GatedCNNBlock


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.dim_attn = dim // 3
        self.dim_gated = dim // 3
        self.dim_mlp = dim - self.dim_attn - self.dim_gated
        a = self.dim_attn
        self.qkv = nn.Conv2d(a, a * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(a * 3, a * 3, kernel_size=3, padding=1, groups=a * 3, bias=bias)
        self.gatedcnn = GatedCNNBlock(self.dim_gated)
        m = self.dim_mlp
        self.mlp = nn.Sequential(nn.Conv1d(m, m * 2, 1, bias=bias), nn.GELU(), nn.Conv1d(m * 2, m, 1, bias=bias))
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.alpha_att = nn.Parameter(torch.ones(1))
        self.alpha_gated = nn.Parameter(torch.ones(1))
        self.alpha_mlp = nn.Parameter(torch.ones(1))

    def forward(self, x):
        b, c, h, w = x.shape
        x_attn, x_gated, x_mlp = torch.split(x, [self.dim_attn, self.dim_gated, self.dim_mlp], dim=1)
        q, k, v = self.qkv_dwconv(self.qkv(x_attn)).chunk(3, dim=1)
        hd = self.num_heads
        q = q.reshape(b, hd, -1, h * w)
        k = k.reshape(b, hd, -1, h * w)
        v = v.reshape(b, hd, -1, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        out_att = (attn @ v).reshape(b, -1, h, w)
        out_gated = self.gatedcnn(x_gated)
        out_mlp = self.mlp(x_mlp.view(b, self.dim_mlp, h * w)).view(b, self.dim_mlp, h, w)
        out = torch.cat((out_att + self.alpha_att * torch.sigmoid(out_gated + out_mlp),
                         out_gated + self.alpha_gated * torch.sigmoid(out_att + out_mlp),
                         out_mlp + self.alpha_mlp * torch.sigmoid(out_att + out_gated)), dim=1)
        return self.project_out(out)
