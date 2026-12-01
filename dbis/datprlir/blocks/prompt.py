"""The task-prompt parts of DATPRL-IR (promptrestormerv3_arch.py and promptpoolnafnetv3_arch.py of the authors):
the degradation feature mapper, the degradation prompt pool (top-k retrieval) and the prompt-enhanced Restormer block
(single-token cross-attention fusion)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .restormer import Attention, FeedForward, LayerNorm


class DegradationFeatureMapper(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.mapper = nn.Sequential(
            nn.AdaptiveAvgPool2d(4), nn.Conv2d(input_dim, input_dim // 2, 3, 1, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Conv2d(input_dim // 2, input_dim // 4, 3, 1, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(input_dim // 4, output_dim))

    def forward(self, x):
        return self.mapper(x)


class DegradationPromptPool(nn.Module):
    """Keys / values of the prompt pool; the query picks the top_k keys by cosine similarity (temperature clamped to
    [0.1, 2]), their values are softmax-weighted, flattened and aggregated by Linear + LayerNorm + GELU.
    Inference only: the training-time noise on the similarity is not reproduced."""

    def __init__(self, pool_size=15, prompt_dim=1024, top_k=3, value_num_tokens=2):
        super().__init__()
        self.top_k = top_k
        self.prompt_keys = nn.Parameter(torch.empty(pool_size, prompt_dim))
        self.prompt_values = nn.Parameter(torch.empty(pool_size, value_num_tokens, prompt_dim))
        self.temperature = nn.Parameter(torch.ones(()))
        self.value_aggregation = nn.Sequential(nn.Linear(value_num_tokens * prompt_dim, prompt_dim),
                                               nn.LayerNorm(prompt_dim), nn.GELU())

    def forward(self, q):
        sim = F.normalize(q, dim=1) @ F.normalize(self.prompt_keys, dim=1).t()
        sim = sim / torch.clamp(self.temperature, min=0.1, max=2.0)
        _, idx = torch.topk(sim, k=self.top_k, dim=1)
        vals = self.prompt_values[idx]                                       # [B, k, T, P]
        w = F.softmax(torch.gather(sim, 1, idx), dim=1)[..., None, None]
        agg = (vals * w).sum(dim=1)
        return self.value_aggregation(agg.reshape(agg.shape[0], -1)), idx


class PromptEnhancedTransformerBlock(nn.Module):
    """Restormer block whose attention branch sees the features fused with the prompt (fusion 'cross_attention')."""

    def __init__(self, dim, num_heads, ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias",
                 prompt_dim=1024):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.feature_weight = nn.Parameter(torch.full((1,), 0.5))
        self.prompt_weight = nn.Parameter(torch.full((1,), 0.5))
        self.cross_attn_q = nn.Linear(dim, dim)
        self.cross_attn_k = nn.Linear(prompt_dim, dim)
        self.cross_attn_v = nn.Linear(prompt_dim, dim)
        self.cross_attn_out = nn.Linear(dim, dim)
        self.prompt_norm = nn.LayerNorm(prompt_dim)

    def fuse(self, x, prompt):
        B, C, H, W = x.shape
        feat_w, pr_w = torch.softmax(torch.stack([self.feature_weight, self.prompt_weight]), dim=0)
        x_flat = x.view(B, C, -1).transpose(1, 2)
        p = self.prompt_norm(prompt.unsqueeze(1))
        q = self.cross_attn_q(x_flat) * feat_w
        k = self.cross_attn_k(p) * pr_w
        v = self.cross_attn_v(p) * pr_w
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (C ** 0.5), dim=-1)   # one key: all ones
        out = self.cross_attn_out(torch.matmul(attn, v))
        return x * feat_w + out.transpose(1, 2).reshape(B, C, H, W)

    def forward(self, x, prompt):
        x_in = self.fuse(x, prompt)
        x = x + self.attn(self.norm1(x_in))
        return x + self.ffn(self.norm2(x))
