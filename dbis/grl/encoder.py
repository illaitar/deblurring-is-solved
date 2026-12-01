"""The encoder of GRL: the first conv, the start LayerNorm and the transformer stages (all at full resolution; GRL
has no down-sampling), then the end LayerNorm. The full network (net.py) subclasses it, so its modules keep the
authors' names (conv_first, norm_start, layers, norm_end) in the weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.ops import bchw_to_blc, blc_to_bchw, table_index_mask
from .blocks.stage import TransformerStage

RGB_MEAN = (0.4488, 0.4371, 0.4040)


class GRLEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [embed_dim ch at 1 after each stage, the last one after norm_end], for the
    input reflect-padded to a multiple of 96 and mean-subtracted as the network does it. Defaults: GRL-B for motion
    deblurring (config/model/grl/grl_base.yaml + config/experiment/db_motion/grl_p480.yaml)."""

    def __init__(self, in_channels=3, embed_dim=180, depths=(4, 4, 8, 8, 8, 4, 4), num_heads_window=(3,) * 7,
                 num_heads_stripe=(3,) * 7, window_size=12, stripe_size=(48, 96), stripe_groups=(None, None),
                 stripe_shift=True, mlp_ratio=2.0, anchor_window_down_factor=4, local_connection=True, img_range=1.0,
                 **_):
        super().__init__()
        self.window_size = (window_size, window_size)
        self.stripe_size = list(stripe_size)
        self.stripe_groups = list(stripe_groups)
        self.anchor_window_down_factor = anchor_window_down_factor
        self.img_range = img_range
        mss = max(0 if s is None else s for s in stripe_size)
        msg = max(0 if s is None else s for s in stripe_groups) * anchor_window_down_factor
        self.pad_size = max(window_size, mss, msg)
        self.conv_first = nn.Conv2d(in_channels, embed_dim, 3, 1, 1)
        self.norm_start = nn.LayerNorm(embed_dim)
        self.layers = nn.ModuleList(
            TransformerStage(embed_dim, d, num_heads_window[i], num_heads_stripe[i], self.window_size,
                             self.stripe_size, self.stripe_groups, stripe_shift, mlp_ratio, True,
                             anchor_window_down_factor, local_connection)
            for i, d in enumerate(depths))
        self.norm_end = nn.LayerNorm(embed_dim)
        self.feature_info = [{"num_chs": embed_dim, "reduction": 1, "module": f"layers.{i}"} for i in range(len(depths))]
        self.feature_info[-1]["module"] = "norm_end"
        self._tim = {}

    def tables(self, x_size, device):
        """The relative-position tables / indices and shift masks for a feature map of x_size (cached per size)."""
        key = (tuple(x_size), str(device))
        if key not in self._tim:
            t = table_index_mask(x_size, self.window_size, self.stripe_size, self.stripe_groups,
                                 self.anchor_window_down_factor)
            self._tim[key] = {k: v.to(device) for k, v in t.items()}
        return self._tim[key]

    def check_image_size(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.pad_size, -w % self.pad_size
        try:
            return F.pad(x, (0, pw, 0, ph), "reflect")
        except (RuntimeError, ValueError):            # the authors fall back to zeros when reflect cannot pad
            return F.pad(x, (0, pw, 0, ph), "constant")

    @staticmethod
    def mean(x):
        return torch.tensor(RGB_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)

    def normalize(self, x):
        return (x - self.mean(x)) * self.img_range

    def features(self, x_first, all_stages=False):
        x_size = (x_first.shape[2], x_first.shape[3])
        x = self.norm_start(bchw_to_blc(x_first))
        tim = self.tables(x_size, x.device)
        feats = []
        for layer in self.layers:
            x = layer(x, x_size, tim)
            if all_stages:
                feats.append(blc_to_bchw(x, x_size))
        x = blc_to_bchw(self.norm_end(x), x_size)
        return feats[:-1] + [x] if all_stages else x

    def forward(self, x):
        return self.features(self.conv_first(self.normalize(self.check_image_size(x))), all_stages=True)
