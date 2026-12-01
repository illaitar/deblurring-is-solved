"""LightningDiT-XL/1 of SLAIR (models/lightningdit_addy.py): the latent of the degraded frame is both the ODE state x and
the condition y (patch embedding + SimpleConditionUNet + sin-cos positions), adaLN blocks with QK RMSNorm, 2-D RoPE and
SwiGLU. Inference only (no dropout, no label embedder, no CFG)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import VisionRotaryEmbeddingFast, apply_rope


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class PatchEmbed(nn.Module):
    """timm PatchEmbed with img_size None: conv p x p stride p, then (B, HW, C)."""

    def __init__(self, patch_size, cin, dim):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(cin, dim, patch_size, patch_size, bias=True)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.frequency_embedding_size = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def _dsconv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, 1, 1, groups=cin, bias=False), nn.GroupNorm(min(8, cin), cin), nn.SiLU(),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.GroupNorm(min(8, cout), cout), nn.SiLU())


class SimpleConditionUNet(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        r = dim // reduction
        self.enc1 = _dsconv(dim, r)
        self.downsample1 = nn.Conv2d(r, r, 3, stride=2, padding=1, groups=r)
        self.enc2 = _dsconv(r, r)
        self.downsample2 = nn.Conv2d(r, r, 3, stride=2, padding=1, groups=r)
        self.mid = _dsconv(r, r)
        self.upsample1 = nn.ConvTranspose2d(r, r, 2, stride=2, groups=r)
        self.dec1 = _dsconv(2 * r, r)
        self.upsample2 = nn.ConvTranspose2d(r, r, 2, stride=2, groups=r)
        self.dec2 = _dsconv(2 * r, r)
        self.input_compress = nn.Conv2d(dim, dim // 2, 1)
        self.final_proj = nn.Conv2d(r, dim // 2, 1)

    def forward(self, c, ph, pw):
        B, T, D = c.shape
        cs = c.view(B, ph, pw, D).permute(0, 3, 1, 2)
        e1 = self.enc1(cs)
        e2 = self.enc2(self.downsample1(e1))
        m = self.upsample1(self.mid(self.downsample2(e2)))
        if m.shape[2:] != e2.shape[2:]:
            m = F.interpolate(m, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.upsample2(self.dec1(torch.cat([e2, m], dim=1)))
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([e1, d1], dim=1))
        full = torch.zeros(B, D, ph, pw, device=cs.device, dtype=cs.dtype)
        full[:, 0::2] = self.input_compress(cs)
        full[:, 1::2] = self.final_proj(d2)
        return full.permute(0, 2, 3, 1).contiguous().view(B, ph * pw, D)


class LightningDiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.mlp = SwiGLUFFN(dim, int(2 / 3 * int(dim * mlp_ratio)))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def forward(self, x, c, rope):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + g1 * self.attn(_mod3(self.norm1(x), s1, sc1), rope)
        return x + g2 * self.mlp(_mod3(self.norm2(x), s2, sc2))


def _mod3(x, shift, scale):
    """modulate() of the authors with a per-token condition (scale and shift already [B, T, D])."""
    if scale.ndim == 2:
        scale = scale.unsqueeze(1)
    if shift.ndim == 2:
        shift = shift.unsqueeze(1)
    return x * (1 + scale) + shift


class FinalLayer(nn.Module):
    def __init__(self, dim, patch_size, cout):
        super().__init__()
        self.norm_final = RMSNorm(dim)
        self.linear = nn.Linear(dim, patch_size * patch_size * cout, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(_mod3(self.norm_final(x), shift, scale))


def sincos_pos_embed(dim, ph, pw, device):
    """get_2d_sincos_pos_embed(dim, (ph, pw)) of the authors (grid scaled to 45 cells, w first), float64 -> float32."""
    gh = torch.arange(ph, dtype=torch.float32) / ph * 45
    gw = torch.arange(pw, dtype=torch.float32) / pw * 45
    g0, g1 = torch.meshgrid(gw, gh, indexing="xy")          # np.meshgrid(grid_w, grid_h): shape (ph, pw)

    def one(d, pos):
        omega = torch.arange(d // 2, dtype=torch.float64) / (d / 2.)
        omega = 1. / 10000 ** omega
        out = pos.reshape(-1).double()[:, None] * omega[None]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    emb = torch.cat([one(dim // 2, g0), one(dim // 2, g1)], dim=1)
    return emb.float().unsqueeze(0).to(device)


class LightningDiT(nn.Module):
    def __init__(self, input_size=32, patch_size=1, in_channels=32, hidden_size=1152, depth=28, num_heads=16,
                 mlp_ratio=4.0):
        super().__init__()
        self.patch_size, self.hidden_size, self.out_channels = patch_size, hidden_size, in_channels
        self.x_embedder = PatchEmbed(patch_size, in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = PatchEmbed(patch_size, in_channels, hidden_size)
        self.condition_unet = SimpleConditionUNet(hidden_size)
        self.feat_rope = VisionRotaryEmbeddingFast(hidden_size // num_heads // 2, pt_seq_len=input_size // patch_size)
        self.blocks = nn.ModuleList([LightningDiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        n = (input_size // patch_size) ** 2
        self.register_buffer("pos_embed", torch.zeros(1, n, hidden_size))      # unused, in the checkpoint
        self.register_buffer("pos_embed_y", torch.zeros(1, n, hidden_size))
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)

    def unpatchify(self, x, h, w):
        c, p = self.out_channels, self.patch_size
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(self, x, t, y):
        _, _, H, W = x.shape
        ph, pw = H // self.patch_size, W // self.patch_size
        pos = sincos_pos_embed(self.hidden_size, ph, pw, x.device)
        x = self.x_embedder(x) + pos
        t = self.t_embedder(t)
        c = self.condition_unet(self.y_embedder(y), ph, pw) + pos + t.unsqueeze(1)
        rope = self.feat_rope.for_hw(ph, pw)
        for block in self.blocks:
            x = block(x, c, rope)
        return self.unpatchify(self.final_layer(x, c), ph, pw)
