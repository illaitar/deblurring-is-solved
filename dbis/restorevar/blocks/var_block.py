"""The VAR transformer block of RestoreVAR (models/basic_var.py): self-attention over the token pyramid (L2-normalised
q/k, 2-D RoPE, KV cache at inference), MLP, then cross-attention to the latent of the degraded frame. No AdaLN (the
authors' AdaLNSelfAttn keeps the name but uses a plain LayerNorm without affine). RoPE tables are stored as real
[L, d/4*2, 2] float32 tensors (view_as_real of the authors' complex64 buffers)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

_MAX_SCALE_MUL = float(torch.log(torch.tensor(100.0, device="cpu")))   # the authors' float32 log(100)


def _rope(x, f):
    """x [B, H, L, d], f complex [L, d/2] -> rotated, same dtype (apply_rotary_emb of the authors)."""
    xp = x.permute(0, 2, 1, 3)
    xc = torch.view_as_complex(xp.float().reshape(*xp.shape[:-1], -1, 2))
    out = torch.view_as_real(xc * f.view(1, f.shape[0], 1, f.shape[1])).flatten(3)
    return out.type_as(x).permute(0, 2, 1, 3)


class FFN(nn.Module):
    def __init__(self, c, hidden):
        super().__init__()
        self.fc1 = nn.Linear(c, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SelfAttention(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=16):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, embed_dim // num_heads
        self.scale_mul_1H11 = nn.Parameter(torch.empty(1, num_heads, 1, 1))
        self.mat_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.q_bias, self.v_bias = nn.Parameter(torch.empty(embed_dim)), nn.Parameter(torch.empty(embed_dim))
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.caching, self.cached_k, self.cached_v = False, None, None

    def kv_caching(self, enable):
        self.caching, self.cached_k, self.cached_v = enable, None, None

    def forward(self, x, attn_bias, freqs_cis):
        B, L, C = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.q_bias), self.v_bias))
        qkv = F.linear(x, self.mat_qkv.weight, bias).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        scale_mul = self.scale_mul_1H11.clamp_max(_MAX_SCALE_MUL).exp()
        q = F.normalize(q, dim=-1).mul(scale_mul)
        k = F.normalize(k, dim=-1)
        q, k = _rope(q, freqs_cis), _rope(k, freqs_cis)
        if self.caching:
            if self.cached_k is None:
                self.cached_k, self.cached_v = k, v
            else:
                k = self.cached_k = torch.cat((self.cached_k, k), dim=2)
                v = self.cached_v = torch.cat((self.cached_v, v), dim=2)
        oup = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0, scale=1)
        return self.proj(oup.transpose(1, 2).reshape(B, L, C))


class CrossAttention(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=16):
        super().__init__()
        self.num_heads = num_heads
        self.scale_mul_1H11 = nn.Parameter(torch.empty(1, num_heads, 1, 1))
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.kv_proj = nn.Linear(embed_dim, embed_dim * 2, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.gain = nn.Parameter(torch.empty(()))

    def _heads(self, t):
        b, l, c = t.shape
        return t.view(b, l, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)

    def forward(self, x_q, x_kv, freqs_cis, freqs_cis_cross):
        q = self.q_proj(self.norm_q(x_q))
        k, v = self.kv_proj(self.norm_kv(x_kv)).chunk(2, dim=-1)
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        scale_mul = self.scale_mul_1H11.clamp_max(_MAX_SCALE_MUL).exp()
        q = F.normalize(q, dim=-1) * scale_mul
        k = F.normalize(k, dim=-1)
        q, k = _rope(q, freqs_cis), _rope(k, freqs_cis_cross)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * 1.0, dim=-1)
        out = torch.matmul(attn, v)
        b, h, l, d = out.shape
        return self.gain * self.out_proj(out.permute(0, 2, 1, 3).reshape(b, l, h * d))


class AdaLNSelfAttn(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=16, mlp_ratio=4.0, norm_eps=1e-6):
        super().__init__()
        self.attn = SelfAttention(embed_dim, num_heads)
        self.ffn = FFN(embed_dim, round(embed_dim * mlp_ratio))
        self.ln_wo_grad = nn.LayerNorm(embed_dim, eps=norm_eps, elementwise_affine=False)
        self.cross_attn = CrossAttention(embed_dim, num_heads)

    def forward(self, x, attn_bias, condition, freqs_cis, freqs_cis_cross):
        x = x + self.attn(self.ln_wo_grad(x), attn_bias=attn_bias, freqs_cis=freqs_cis)
        x = x + self.ffn(self.ln_wo_grad(x))
        return x + self.cross_attn(x, condition, freqs_cis, freqs_cis_cross)
