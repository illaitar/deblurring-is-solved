"""The building blocks of MaIRUNet (mairunet_arch.py): ShuffleAttn (sequence shuffle attention), Mlp, LoSh2D (the
four-way selective scan along the NSS orders), VSSBlock, OverlapPatchEmbed, Downsample, Upsample. Same module and
parameter names as the authors."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nss import nss_inverse, nss_scan
from .scan import selective_scan


Y_HALF = False                                   # dbisf: the scan output y stored in float16 (overflows)
FUSED_NORM = True                                # dbisf: blocks/fast.py gate_norm (False: plain torch)


class ShuffleAttn(nn.Module):
    def __init__(self, in_features, out_features, group=4):
        super().__init__()
        self.group = group
        self.gating = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                    nn.Conv2d(in_features, out_features, groups=group, kernel_size=1), nn.Sigmoid())

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.group
        x = x.reshape(b, c // g, g, h, w).permute(0, 2, 1, 3, 4).reshape(b, c, h, w)      # channel_shuffle
        x = self.gating(x)
        b, c, h, w = x.shape
        return x.reshape(b, g, c // g, h, w).permute(0, 2, 1, 3, 4).reshape(b, c, h, w)   # channel_rearrange


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LoSh2D(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, ssm_ratio=2.0, bias=False, conv_bias=True):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.d_inner = d_inner = int(ssm_ratio * d_model)
        self.dt_rank = R = math.ceil(d_model / 16)
        K = 4
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=bias)
        self.conv2d = nn.Conv2d(d_inner, d_inner, groups=d_inner, bias=conv_bias, kernel_size=d_conv,
                                padding=(d_conv - 1) // 2)
        self.act = nn.SiLU()
        self.x_proj_weight = nn.Parameter(torch.empty(K, R + 2 * d_state, d_inner))
        self.dt_projs_weight = nn.Parameter(torch.empty(K, d_inner, R))
        self.dt_projs_bias = nn.Parameter(torch.empty(K, d_inner))
        self.A_logs = nn.Parameter(torch.empty(K * d_inner, d_state))
        self.Ds = nn.Parameter(torch.empty(K * d_inner))
        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=bias)
        self.gating = ShuffleAttn(d_inner * 4, d_inner * 4, group=d_inner)

    def forward_core(self, x, ids):
        B, C, H, W = x.shape
        L = H * W
        D, N = self.A_logs.shape
        K, D, R = self.dt_projs_weight.shape
        scan_ids, inv_ids = ids
        xs = nss_scan(x, scan_ids)
        x_dbl = F.conv1d(xs.reshape(B, -1, L), self.x_proj_weight.reshape(-1, D, 1), groups=K)
        dts, Bs, Cs = torch.split(x_dbl.reshape(B, K, -1, L), [R, N, N], dim=2)
        dts = F.conv1d(dts.reshape(B, -1, L), self.dt_projs_weight.reshape(K * D, -1, 1), groups=K)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        out_y = selective_scan(xs, dts, As, Bs, Cs, Ds, self.dt_projs_bias.float().view(-1), True).view(B, K, -1, L)
        return nss_inverse(out_y, inv_ids, (B, -1, H, W))

    def forward(self, x, ids):
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        y = self.forward_core(x, ids)
        y = y * self.gating(y)
        y1, y2, y3, y4 = torch.chunk(y, 4, dim=1)
        y = (y1 + y2 + y3 + y4).permute(0, 2, 3, 1).contiguous()
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)

    def forward_fast(self, x, ids32):
        """dbisf: the same block on token-major tensors, the gather, scan and scatter of the four NSS orders in one
        Triton op (blocks/fast.py), the gating's average pool from the scan's own sums. ids32: (K, L) int32."""
        from .fast import nss_scan4
        B, H, W, _ = x.shape
        L = H * W
        K, Di, R = self.dt_projs_weight.shape
        N = self.d_state
        x, z = self.in_proj(x).chunk(2, dim=-1)
        xc = self.act(self.conv2d(x.permute(0, 3, 1, 2)))
        xt = xc.permute(0, 2, 3, 1).reshape(B, L, Di)
        xdbl = F.linear(xt, self.x_proj_weight.reshape(-1, Di))            # the x_proj of the 4 orders, map order
        half = torch.is_autocast_enabled() or xt.dtype == torch.float16
        # y of the scan in float32 (Y_HALF = False): in float16 it overflows on some frames (REDS 016, RealBlur-R)
        y, ysum = nss_scan4(xt, xdbl, ids32, self.dt_projs_weight.float(), self.dt_projs_bias.float(),
                            -torch.exp(self.A_logs.float()).view(K, Di, N), self.Ds.float().view(K, Di), half and Y_HALF)
        # ShuffleAttn on the pooled sums: channel shuffle, grouped 1x1 conv (groups = Di, 4 -> 4), sigmoid, rearrange,
        # written out in float32 (no autocast); the four orders summed as four products (the reduction over the order
        # fused into out_norm gave wrong results in inductor of torch 2.4)
        conv = self.gating.gating[1]
        m = (ysum / L).transpose(1, 2)[:, :, None, :]                        # (B, Di, 1, K in)
        o = (m * conv.weight.float().view(1, Di, K, K)).sum(-1) + conv.bias.float().view(1, Di, K)
        g = torch.sigmoid(o).transpose(1, 2)                                  # (B, K, Di): weight of order k, channel d
        if FUSED_NORM and z.stride(-1) == 1 and z.stride(-2) * W == z.stride(-3):
            from .fast import gate_norm                  # the weighted sum, out_norm and * silu(z) as one kernel
            y = gate_norm(y, g, z, self.out_norm, torch.float16 if half else torch.float32)
        else:
            y = y.float()
            y = (y[:, :, 0] * g[:, None, 0] + y[:, :, 1] * g[:, None, 1] + y[:, :, 2] * g[:, None, 2]
                 + y[:, :, 3] * g[:, None, 3]).view(B, H, W, Di)
            y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class VSSBlock(nn.Module):
    """x (B, H*W, C) -> (B, H*W, C): scaled residual around LoSh2D, then around the Mlp."""

    def __init__(self, hidden_dim, d_state, ssm_ratio, mlp_ratio):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.self_attention = LoSh2D(hidden_dim, d_state=d_state, ssm_ratio=ssm_ratio)
        self.skip_scale = nn.Parameter(torch.empty(hidden_dim))
        self.mlp = Mlp(hidden_dim, int(hidden_dim * mlp_ratio))
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.empty(hidden_dim))

    fast = False

    def forward(self, inp, ids, x_size):
        B, L, C = inp.shape
        inp = inp.view(B, *x_size, C).contiguous()
        if self.fast:
            x = inp * self.skip_scale + self.self_attention.forward_fast(self.ln_1(inp), ids)
        else:
            x = inp * self.skip_scale + self.self_attention(self.ln_1(inp), ids)
        x = x * self.skip_scale2 + self.mlp(self.ln_2(x))
        return x.view(B, -1, C).contiguous()


def to_tokens(x):            # "b c h w -> b (h w) c"
    return x.flatten(2).transpose(1, 2).contiguous()


def to_map(x, h, w):         # "b (h w) c -> b c h w"
    return x.transpose(1, 2).reshape(x.shape[0], -1, h, w).contiguous()


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return to_tokens(self.proj(x))


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))

    def forward(self, x, H, W):
        return to_tokens(self.body(to_map(x, H, W)))


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))

    def forward(self, x, H, W):
        return to_tokens(self.body(to_map(x, H, W)))
