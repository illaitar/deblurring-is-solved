"""The encoder of Stoformer: input projection, the four encoder stages with their downsamplings and the bottleneck
("conv" in the authors' names). The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.sampling import Downsample, InputProj
from .blocks.stoblock import BasicStoformerLayer

DEPTHS = (1, 2, 8, 8, 2, 8, 8, 2, 1)
HEADS = (1, 2, 4, 8, 16, 16, 8, 4, 2)


class StoformerEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [conv0 (1/1, 32 ch), conv1 (1/2), conv2 (1/4), conv3 (1/8), conv4
    (bottleneck, 1/16, 512 ch)] as [B, C, h, w] maps, for the input replicate-padded to a multiple of 128 as the
    network pads it."""
    mult = 128                       # 4 downsamplings x window 8

    def __init__(self, embed_dim=32, win_size=8, mlp_ratio=4.0, depths=DEPTHS, num_heads=HEADS, **_):
        super().__init__()
        e = embed_dim
        self.input_proj = InputProj(3, e)
        for i in range(4):
            setattr(self, f"encoderlayer_{i}",
                    BasicStoformerLayer(e * 2 ** i, depths[i], num_heads[i], win_size, mlp_ratio))
            setattr(self, f"dowsample_{i}", Downsample(e * 2 ** i, e * 2 ** (i + 1)))
        self.conv = BasicStoformerLayer(e * 16, depths[4], num_heads[4], win_size, mlp_ratio)
        self.feature_info = [{"num_chs": e * 2 ** i, "reduction": 2 ** i, "module": f"encoderlayer_{i}"}
                             for i in range(4)] + [{"num_chs": e * 16, "reduction": 16, "module": "conv"}]

    def encode(self, inp):
        """inp already a multiple of self.mult; returns token maps [B, h*w, C] and their sizes."""
        H, W = inp.shape[-2:]
        y = self.input_proj(inp)
        feats, sizes = [], []
        for i in range(4):
            y = getattr(self, f"encoderlayer_{i}")(y, H, W)
            feats.append(y)
            sizes.append((H, W))
            y = getattr(self, f"dowsample_{i}")(y, H, W)
            H, W = H // 2, W // 2
        feats.append(self.conv(y, H, W))
        sizes.append((H, W))
        return feats, sizes

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % self.mult or w % self.mult) else x
        feats, sizes = self.encode(xp)
        return [f.transpose(1, 2).reshape(f.shape[0], f.shape[2], H, W) for f, (H, W) in zip(feats, sizes)]
