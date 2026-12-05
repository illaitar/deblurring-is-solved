"""The Wan2.1-T2V-1.3B diffusion transformer with RealVDeblur's Temporal Window Mask (model/src/wan_video_dit.py and
wan_video_dit_twin.py: TWinWanModel, DiTBlock, SelfAttention, CrossAttention, RMSNorm, Head; model_fn_wan_video of
realvdeblur_pipeline.py). Attention is torch's scaled_dot_product_attention (the authors' fallback when flash-attn and
sageattention are absent, as in the benchmark environment). Every linear layer of the 30 blocks that RealVDeblur
fine-tuned carries its LoRA factors (blocks/lora.py), merged before the first call as the authors merge them.
Module names follow the authors' (dit.blocks.N.self_attn.q, ...)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import LoRALinear


# ------------------------------------------------------------------------------------------------ helpers (verbatim maths)
def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis(dim, end=1024, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)          # complex128


def precompute_freqs_cis_3d(dim, end=1024, theta=10000.0):
    """The 3D RoPE tables (frames, rows, columns), on the CPU in float64 as the authors build them."""
    with torch.device("cpu"):
        return (precompute_freqs_cis(dim - 2 * (dim // 3), end, theta), precompute_freqs_cis(dim // 3, end, theta),
                precompute_freqs_cis(dim // 3, end, theta))


def rope_apply(x, freqs, num_heads):
    b, s, _ = x.shape
    x = x.view(b, s, num_heads, -1)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


def attention(q, k, v, num_heads):
    """'b s (n d)' tokens -> scaled dot-product attention per head -> 'b s (n d)'."""
    b, s, _ = q.shape
    q, k, v = (t.view(t.shape[0], t.shape[1], num_heads, -1).transpose(1, 2) for t in (q, k, v))
    x = F.scaled_dot_product_attention(q, k, v)
    return x.transpose(1, 2).reshape(b, s, -1)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


@torch.no_grad()
def build_temporal_window_indices(num_frames, window_size, device=None):
    """(F, W) frame indices each frame attends to: a W-frame window centred on it, clamped at the clip ends."""
    frame_ids = torch.arange(num_frames, device=device)
    starts = (frame_ids - window_size // 2).clamp(min=0, max=num_frames - window_size)
    offsets = torch.arange(window_size, device=device)
    return starts.unsqueeze(1) + offsets.unsqueeze(0)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


# ------------------------------------------------------------------------------------------------ blocks
class SelfAttention(nn.Module):
    """Self-attention with 3D RoPE; with the Temporal Window Mask each frame's queries see the keys of a
    temporal_window_size-frame window (global attention when the clip is not longer than the window)."""

    def __init__(self, dim, num_heads, eps=1e-6, temporal_window_size=21, chunk_frames=4, rank=64):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.q, self.k, self.v, self.o = (LoRALinear(dim, dim, rank) for _ in range(4))
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.temporal_window_size = temporal_window_size
        self.chunk_frames = chunk_frames

    def _global(self, x, freqs):
        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads)
        v = self.v(x)
        return self.o(attention(q, k, v, self.num_heads))

    def _sliding(self, x, freqs, grid_size):
        """All windows gathered at once (the authors' path for clips up to chunk_threshold_frames)."""
        f, h, w = grid_size
        B, _, D = x.shape
        hw = h * w
        W = min(self.temporal_window_size, f)
        indices = build_temporal_window_indices(f, W, device=x.device)
        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads).view(B, f, hw, D)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads).view(B, f, hw, D)
        v = self.v(x).view(B, f, hw, D)
        k_g = k[:, indices].reshape(B * f, W * hw, D)
        v_g = v[:, indices].reshape(B * f, W * hw, D)
        q = q.reshape(B * f, hw, D)
        x = attention(q, k_g, v_g, self.num_heads).reshape(B, f * hw, D)
        return self.o(x)

    def _chunked(self, x, freqs, grid_size):
        """The same windows, chunk_frames query frames at a time, keys and values computed for the frames their windows
        cover (the authors' long-clip path, _forward_chunked_sliding_window)."""
        f, h, w = grid_size
        B, S, D = x.shape
        hw = h * w
        W = min(self.temporal_window_size, f)
        C = self.chunk_frames
        indices = build_temporal_window_indices(f, W, device=x.device)
        output = torch.empty(B, S, D, dtype=x.dtype, device=x.device)
        for c_start in range(0, f, C):
            c_end = min(c_start + C, f)
            c_len = c_end - c_start
            q_sl = slice(c_start * hw, c_end * hw)
            q_c = rope_apply(self.norm_q(self.q(x[:, q_sl])), freqs[q_sl], self.num_heads).reshape(B * c_len, hw, D)
            idx_c = indices[c_start:c_end]
            kv0, kv1 = idx_c.min().item(), idx_c.max().item() + 1
            kv_sl = slice(kv0 * hw, kv1 * hw)
            k_local = rope_apply(self.norm_k(self.k(x[:, kv_sl])), freqs[kv_sl], self.num_heads).view(B, kv1 - kv0, hw, D)
            v_local = self.v(x[:, kv_sl]).view(B, kv1 - kv0, hw, D)
            local_idx = idx_c - kv0
            k_c = k_local[:, local_idx].reshape(B * c_len, W * hw, D)
            v_c = v_local[:, local_idx].reshape(B * c_len, W * hw, D)
            del k_local, v_local
            out_c = attention(q_c, k_c, v_c, self.num_heads).reshape(B, c_len * hw, D)
            output[:, q_sl] = self.o(out_c)
            del q_c, k_c, v_c, out_c
        return output

    def forward(self, x, freqs, grid_size, chunk_threshold_frames=180):
        if self.temporal_window_size <= 0 or grid_size is None:
            return self._global(x, freqs)
        f = grid_size[0]
        if min(self.temporal_window_size, f) >= f:
            return self._global(x, freqs)
        if f <= chunk_threshold_frames:
            return self._sliding(x, freqs, grid_size)
        return self._chunked(x, freqs, grid_size)


class CrossAttention(nn.Module):
    """Attention from the video tokens to the (fixed) text context."""

    def __init__(self, dim, num_heads, eps=1e-6, rank=64):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.q, self.k, self.v, self.o = (LoRALinear(dim, dim, rank) for _ in range(4))
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x, ctx):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        return self.o(attention(q, k, v, self.num_heads))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, eps=1e-6, temporal_window_size=21, chunk_frames=4, rank=64):
        super().__init__()
        self.dim, self.num_heads, self.ffn_dim = dim, num_heads, ffn_dim
        self.chunk_frames = chunk_frames
        self.self_attn = SelfAttention(dim, num_heads, eps, temporal_window_size, chunk_frames, rank)
        self.cross_attn = CrossAttention(dim, num_heads, eps, rank)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(LoRALinear(dim, ffn_dim, rank), nn.GELU(approximate="tanh"),
                                 LoRALinear(ffn_dim, dim, rank))
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

    def _chunked_ffn(self, x, shift_mlp, scale_mlp, gate_mlp, f, hw):
        C = self.chunk_frames
        for c_start in range(0, f, C):
            c_end = min(c_start + C, f)
            sl = slice(c_start * hw, c_end * hw)
            ffn_out = self.ffn(modulate(self.norm2(x[:, sl]), shift_mlp, scale_mlp))
            x[:, sl] = x[:, sl] + gate_mlp * ffn_out
            del ffn_out
        return x

    def forward(self, x, context, t_mod, freqs, latent_size, chunk_threshold_frames=180):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa * self.self_attn(input_x, freqs, latent_size, chunk_threshold_frames)
        del input_x
        x = x + self.cross_attn(self.norm3(x), context)
        if latent_size[0] > chunk_threshold_frames:
            f, h, w = latent_size
            return self._chunked_ffn(x, shift_mlp, scale_mlp, gate_mlp, f, h * w)
        return x + gate_mlp * self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, x, t_mod):
        """t_mod [B, 1, dim] (model_fn_wan_video unsqueezes the time embedding)."""
        shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
                        + t_mod.unsqueeze(2)).chunk(2, dim=2)
        return self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))


class WanDiT(nn.Module):
    """TWinWanModel of Wan2.1-T2V-1.3B (dim 1536, 30 blocks, 12 heads, ffn 8960, patch 1x2x2, text dim 4096) with
    RealVDeblur's window (temporal_window_size 21, chunk_frames 4) and LoRA rank 64."""

    def __init__(self, dim=1536, in_dim=16, ffn_dim=8960, out_dim=16, text_dim=4096, freq_dim=256, eps=1e-6,
                 patch_size=(1, 2, 2), num_heads=12, num_layers=30, temporal_window_size=21, chunk_frames=4, rank=64):
        super().__init__()
        self.dim, self.in_dim, self.freq_dim, self.num_heads = dim, in_dim, freq_dim, num_heads
        self.patch_size = tuple(patch_size)
        self.temporal_window_size = temporal_window_size
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads, ffn_dim, eps, temporal_window_size, chunk_frames, rank)
                                     for _ in range(num_layers)])
        self.head = Head(dim, out_dim, self.patch_size, eps)
        self._freqs = None              # the RoPE tables, made on the CPU at the first call (not on the meta device)

    def freqs(self):
        if self._freqs is None:
            self._freqs = precompute_freqs_cis_3d(self.dim // self.num_heads)
        return self._freqs

    def unpatchify(self, x, grid_size):
        """'b (f h w) (x y z c) -> b c (f x) (h y) (w z)'."""
        f, h, w = grid_size
        px, py, pz = self.patch_size
        b = x.shape[0]
        x = x.view(b, f, h, w, px, py, pz, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.reshape(b, -1, f * px, h * py, w * pz)

    def forward(self, latents, timestep, context, cond_tokens, chunk_threshold_frames=180):
        """model_fn_wan_video: latents [B, 16, f, h, w], timestep [1], context [B, 512, 4096], cond_tokens
        [B, f h w / 4, dim] (the blurry frames' latents through blurry_patch_embedding) -> velocity [B, 16, f, h, w]."""
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        x = latents
        if context.shape[0] != x.shape[0]:
            context = torch.concat([context] * x.shape[0], dim=0)
        if len(t.shape) == 2:
            t = t.unsqueeze(1)
        x = self.patch_embedding(x)
        f, h, w = x.shape[2:]
        x = x.flatten(2).transpose(1, 2).contiguous()             # 'b c f h w -> b (f h w) c'
        x = x + cond_tokens
        fr = self.freqs()
        freqs = torch.cat([fr[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                           fr[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                           fr[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        for block in self.blocks:
            x = block(x, context, t_mod, freqs, (f, h, w), chunk_threshold_frames)
        x = self.head(x, t)
        return self.unpatchify(x, (f, h, w))
