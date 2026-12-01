"""The mixture of complexity experts of MoCE-IR (src/net/moce_ir.py): FFT-attention experts of growing patch size,
the noisy top-k router, the adapter layer, the decoder block and group, and the frequency embedding of the bottleneck.

The router adds Gaussian noise to the gate logits also at test time (the authors' RoutingFunction.forward). For a
reproducible result the network draws that noise from a generator seeded per forward call (MoCEIR.seed, 0 as the
benchmark seeds every frame), which gives the same numbers as torch.manual_seed(seed) before the authors' call."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import Attention, CrossAttention, FeedForward, LayerNorm


class FFTAttention(nn.Module):
    """Expert body: q * k product in the Fourier domain of non-overlapping patch_size x patch_size patches."""

    def __init__(self, dim, patch_size, **_):
        super().__init__()
        self.patch_size = patch_size
        self.q = nn.Conv2d(dim, dim, 1, bias=False)
        self.q_dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.kv = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, 7, 1, 3, groups=dim * 2)
        self.norm = LayerNorm(dim, "WithBias")
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def _patches(self, x):
        p = self.patch_size
        x = F.pad(x, (0, -x.shape[-1] % p, 0, -x.shape[-2] % p))
        b, c, h, w = x.shape
        return x.view(b, c, h // p, p, w // p, p).permute(0, 1, 2, 4, 3, 5)

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size
        q = self.q_dwconv(self.q(x))
        k, v = self.kv_dwconv(self.kv(x)).chunk(2, dim=1)
        out = torch.fft.irfft2(torch.fft.rfft2(self._patches(q).float()) * torch.fft.rfft2(self._patches(k).float()),
                               s=(p, p))
        hp, wp = out.shape[2], out.shape[3]
        out = out.permute(0, 1, 2, 4, 3, 5).reshape(b, c, hp * p, wp * p)[:, :, :h, :w]
        return self.proj_out(self.norm(out) * v)


class ModExpert(nn.Module):
    """Low-rank expert: project to rank, FFT attention gated by SiLU of the shared features, project back, residual.
    (The authors' depth loop re-applies the step to the same input, so any depth gives one step.)"""

    def __init__(self, dim, rank, depth, patch_size, kernel_size):
        super().__init__()
        self.depth = depth
        self.proj = nn.ModuleList([nn.Conv2d(dim, rank, 1, bias=False), nn.Conv2d(dim, rank, 1, bias=False),
                                   nn.Conv2d(rank, dim, 1, bias=False)])
        self.body = FFTAttention(rank, kernel_size=kernel_size, patch_size=patch_size)

    def forward(self, x, shared):
        if x.shape[0] == 0:
            return x
        y = self.body(self.proj[0](x)) * F.silu(self.proj[1](shared))
        return self.proj[2](y) + x


class Expert(nn.Sequential):
    """The authors' MySequential holding one ModExpert (keeps the weight names experts.<i>.0.*)."""

    def forward(self, x, shared):
        for layer in self:
            x = layer(x, shared)
        return x


class RoutingFunction(nn.Module):
    def __init__(self, dim, freq_dim, num_experts, k, complexity, complexity_scale="max"):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(dim, num_experts, bias=False))
        self.freq_gate = nn.Linear(freq_dim, num_experts, bias=False)
        if complexity_scale == "min":
            complexity = complexity / complexity.min()
        elif complexity_scale == "max":
            complexity = complexity / complexity.max()
        self.register_buffer("complexity", complexity)      # used only by the authors' training loss; kept for strict load
        self.k = k
        self.noise_std = 1.0 / num_experts
        self.gen = None          # set by MoCEIR.forward: generator of the gate noise (None: the global one)
        self.noisy = True

    def forward(self, x, freq_emb):
        logits = self.gate(x) + self.freq_gate(freq_emb)
        if self.noisy:
            if self.gen is None:
                noise = torch.randn_like(logits)
            else:
                noise = torch.randn(logits.shape, generator=self.gen, device=logits.device, dtype=logits.dtype)
            logits = logits + noise * self.noise_std
        scores = logits.softmax(dim=-1)
        return torch.topk(scores, self.k, dim=-1)


class AdapterLayer(nn.Module):
    def __init__(self, dim, rank, num_experts=4, top_k=1, stage_depth=1, depth_type="constant", rank_type="spread",
                 freq_dim=128, complexity_scale="max"):
        super().__init__()
        patch_sizes = [2 ** (i + 2) for i in range(num_experts)]
        kernel_sizes = [3 + 2 * i for i in range(num_experts)]
        depths = {"lin": [stage_depth + i for i in range(num_experts)],
                  "double": [stage_depth + 2 * i for i in range(num_experts)],
                  "exp": [2 ** i for i in range(num_experts)],
                  "fact": [math.factorial(i + 1) for i in range(num_experts)],
                  "constant": [stage_depth] * num_experts}[depth_type] if not isinstance(depth_type, int) \
            else [depth_type] * num_experts
        ranks = {"constant": [rank] * num_experts, "lin": [rank + i for i in range(num_experts)],
                 "double": [rank + 2 * i for i in range(num_experts)],
                 "exp": [rank ** (i + 1) for i in range(num_experts)],
                 "fact": [math.factorial(rank + i) for i in range(num_experts)],
                 "spread": [dim // 2 ** i for i in range(num_experts)][::-1]}[rank_type]
        self.experts = nn.ModuleList([Expert(ModExpert(dim, r, d, p, ks))
                                      for d, r, p, ks in zip(depths, ranks, patch_sizes, kernel_sizes)])
        self.proj_out = nn.Conv2d(dim, dim, 1, bias=False)
        complexity = torch.tensor([float(sum(p.numel() for p in e.parameters())) for e in self.experts])
        self.routing = RoutingFunction(dim, freq_dim, num_experts, top_k, complexity, complexity_scale)

    def forward(self, x, freq_emb, shared):
        top_v, top_i = self.routing(x, freq_emb)
        outs = []
        for b in range(x.shape[0]):          # the authors' test path (batch 1), applied per sample
            xb, sb = x[b:b + 1], shared[b:b + 1]
            eo = torch.stack([self.experts[int(i)](xb, sb) for i in top_i[b]], dim=1)
            outs.append((top_v[b:b + 1, :, None, None, None] * eo).sum(dim=1))
        return self.proj_out(torch.cat(outs) if len(outs) > 1 else outs[0])


class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, rank, num_experts, top_k,
                 depth_type, rank_type, stage_depth, freq_dim, complexity_scale):
        super().__init__()
        self.norms = nn.ModuleList([LayerNorm(dim, LayerNorm_type), LayerNorm(dim, LayerNorm_type)])
        self.proj = nn.ModuleList([nn.Conv2d(dim, dim, 1), nn.Conv2d(dim, dim, 1)])
        self.shared = Attention(dim, num_heads, bias)
        self.mixer = CrossAttention(dim, num_heads, bias)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.adapter = AdapterLayer(dim, rank, num_experts, top_k, stage_depth, depth_type, rank_type, freq_dim,
                                    complexity_scale)

    def forward(self, x, freq_emb):
        shortcut = x
        x = self.norms[0](x)
        x_s = self.shared(self.proj[0](x))
        x_a = self.adapter(self.proj[1](x), freq_emb, x_s)
        x = self.mixer(x_a, x_s) + shortcut
        return x + self.ffn(self.norms[1](x))


class DecoderResidualGroup(nn.Module):
    def __init__(self, dim, num_heads, num_blocks, ffn_expansion, LayerNorm_type, bias, **kw):
        super().__init__()
        self.layers = nn.ModuleList([DecoderBlock(dim, num_heads, ffn_expansion, bias, LayerNorm_type, **kw)
                                     for _ in range(num_blocks)])

    def forward(self, x, freq_emb):
        for layer in self.layers:
            x = layer(x, freq_emb)
        return x


class HighPassConv2d(nn.Module):
    """Depthwise 3x3 Laplacian (8 centre, -1 around); its weights are in the checkpoint."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1, bias=False, groups=c)

    def forward(self, x):
        return self.conv(x)


class FrequencyEmbedding(nn.Module):
    """High-pass filtered bottleneck, averaged over space, through an MLP: the router's frequency input."""

    def __init__(self, dim):
        super().__init__()
        self.high_conv = nn.Sequential(HighPassConv2d(dim), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        return self.mlp(self.high_conv(x).mean(dim=(-2, -1)))
