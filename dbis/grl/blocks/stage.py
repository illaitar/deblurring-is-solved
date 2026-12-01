"""The GRL transformer block (mixed attention + local channel-attention conv branch + MLP, post-norm residuals) and
the transformer stage (blocks, then a 3x3 conv, with a residual over the stage). The authors'
EfficientMixAttnTransformerBlock and TransformerStage."""
import torch.nn as nn

from .attention import MixedAttention
from .ops import bchw_to_blc, blc_to_bchw


class ChannelAttention(nn.Module):
    def __init__(self, num_feat, reduction=16):
        super().__init__()
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(num_feat, num_feat // reduction, 1),
                                       nn.ReLU(inplace=True), nn.Conv2d(num_feat // reduction, num_feat, 1),
                                       nn.Sigmoid())

    def forward(self, x):
        return x * self.attention(x)


class CAB(nn.Module):
    def __init__(self, num_feat, compress_ratio=4, reduction=18):
        super().__init__()
        self.cab = nn.Sequential(nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1), nn.GELU(),
                                 nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
                                 ChannelAttention(num_feat, reduction))

    def forward(self, x, x_size):
        return bchw_to_blc(self.cab(blc_to_bchw(x, x_size).contiguous()))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class EfficientMixAttnTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads_w, num_heads_s, window_size, window_shift, stripe_size, stripe_groups,
                 stripe_shift, stripe_type, mlp_ratio=2.0, qkv_bias=True, anchor_window_down_factor=1,
                 local_connection=True):
        super().__init__()
        self.window_shift = window_shift
        self.stripe_shift = stripe_shift
        self.stripe_type = stripe_type
        if stripe_type == "W":
            stripe_size, stripe_groups = stripe_size[::-1], stripe_groups[::-1]
        self.local_connection = local_connection
        self.attn = MixedAttention(dim, num_heads_w, num_heads_s, window_size, window_shift, stripe_size,
                                   stripe_groups, stripe_shift, qkv_bias, anchor_window_down_factor)
        self.norm1 = nn.LayerNorm(dim)
        if local_connection:
            self.conv = CAB(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.norm2 = nn.LayerNorm(dim)

    def _pick(self, a):
        v = "sv" if self.stripe_type == "W" else "sh"
        return {"table_w": a["table_w"], "index_w": a["index_w"], "table_s": a[f"table_{v}"],
                "index_a2w": a[f"index_{v}_a2w"], "index_w2a": a[f"index_{v}_w2a"],
                "mask_w": a["mask_w"] if self.window_shift else None,
                "mask_a2w": a[f"mask_{v}_a2w"] if self.stripe_shift else None,
                "mask_w2a": a[f"mask_{v}_w2a"] if self.stripe_shift else None}

    def forward(self, x, x_size, all_tim):
        t = self._pick(all_tim)
        if self.local_connection:
            x = x + self.norm1(self.attn(x, x_size, t)) + self.conv(x, x_size)
        else:
            x = x + self.norm1(self.attn(x, x_size, t))
        return x + self.norm2(self.mlp(x))


class TransformerStage(nn.Module):
    def __init__(self, dim, depth, num_heads_window, num_heads_stripe, window_size, stripe_size, stripe_groups,
                 stripe_shift, mlp_ratio=2.0, qkv_bias=True, anchor_window_down_factor=1, local_connection=True):
        super().__init__()
        self.blocks = nn.ModuleList(
            EfficientMixAttnTransformerBlock(dim, num_heads_window, num_heads_stripe, window_size, i % 2 == 0,
                                             stripe_size, stripe_groups, (i % 4 in (2, 3)) if stripe_shift else False,
                                             "H" if i % 2 == 0 else "W", mlp_ratio, qkv_bias,
                                             anchor_window_down_factor, local_connection)
            for i in range(depth))
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)          # conv_type "1conv"

    def forward(self, x, x_size, tim):
        res = x
        for blk in self.blocks:
            res = blk(res, x_size, tim)
        return bchw_to_blc(self.conv(blc_to_bchw(res, x_size))) + x
