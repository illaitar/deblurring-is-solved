"""The latent refiner of RestoreVAR (models/vae_refiner_rope.py): a ViT over the 32 x 32 latent tokens with
cross-attention to the last hidden states of every VAR scale; predicts a residual added to the greedy latent."""
import torch
import torch.nn as nn


def _heads(t, h):
    b, n, c = t.shape
    return t.view(b, n, h, c // h).permute(0, 2, 1, 3)


def _merge(t):
    b, h, n, d = t.shape
    return t.permute(0, 2, 1, 3).reshape(b, n, h * d)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Identity(),
                                 nn.Linear(hidden, dim), nn.Identity())

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim_head * heads, dim), nn.Identity())

    def forward(self, x):
        q, k, v = (_heads(t, self.heads) for t in self.to_qkv(self.norm(x)).chunk(3, dim=-1))
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        return self.to_out(_merge(torch.matmul(attn, v)))


class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, cond):
        q = _heads(self.to_q(self.norm_q(x)), self.heads)
        k, v = (_heads(t, self.heads) for t in self.to_kv(self.norm_kv(cond)).chunk(2, dim=-1))
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        return self.to_out(_merge(torch.matmul(attn, v)))


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head), FeedForward(dim, mlp_dim),
                                                    CrossAttention(dim, heads)]) for _ in range(depth)])

    def forward(self, x, last_block):
        for attn, ff, ca in self.layers:
            x = attn(x) + x
            x = ff(x) + x
            x = ca(x, last_block) + x
        return self.norm(x)


class Refiner(nn.Module):
    def __init__(self, seq_len=1024, seq_len_cond=2240, in_dim=32, in_dim_cond=1024, out_dim=32, dim=384, depth=12,
                 heads=6, mlp_dim=768):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, dim, bias=False)
        self.proj_in_cond = nn.Linear(in_dim_cond, dim, bias=False)
        self.pos_embedding = nn.Parameter(torch.empty(1, seq_len, dim))
        self.pos_embedding_cond = nn.Parameter(torch.empty(1, seq_len_cond, dim))
        self.transformer = Transformer(dim, depth, heads, dim // heads, mlp_dim)
        self.proj_out = nn.Linear(dim, out_dim, bias=False)
        self.norm_in = nn.LayerNorm(in_dim)
        self.norm_in_cond = nn.LayerNorm(in_dim_cond)

    def forward(self, x, last_block):
        n, nc = x.shape[1], last_block.shape[1]
        h = self.proj_in(self.norm_in(x)) + self.pos_embedding[:, :n]
        c = self.proj_in_cond(self.norm_in_cond(last_block)) + self.pos_embedding_cond[:, :nc]
        return self.proj_out(self.transformer(h, last_block=c)) + x
