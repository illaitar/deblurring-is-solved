"""The per-frame encoder of STDAN: the input block and the two stride-2 encoder stages (features at 1, 1/2 and 1/4),
which every frame passes before the motion branch and the deformable attention. The full network (net.py, STDAN)
subclasses it, so its modules keep the authors' names (inBlock_t, encoder_first, encoder_second)."""
import torch.nn as nn

from .blocks.common import ResBlock, conv_lrelu
from .blocks.stdanetpp import STDANetPP as _STDANetPPArch


class STDANEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], h and w multiples of 4) -> [(n, 32, h, w), (n, 64, h/2, w/2),
    (n, 128, h/4, w/4)]."""

    def __init__(self, in_channels=3, n_feat=32, **_):
        super().__init__()
        self.inBlock_t = nn.Sequential(conv_lrelu(in_channels, n_feat), *[ResBlock(n_feat) for _ in range(3)])
        self.encoder_first = nn.Sequential(conv_lrelu(n_feat, 2 * n_feat, 2), *[ResBlock(2 * n_feat) for _ in range(3)])
        self.encoder_second = nn.Sequential(conv_lrelu(2 * n_feat, 4 * n_feat, 2),
                                            *[ResBlock(4 * n_feat) for _ in range(3)])
        self.feature_info = [{"num_chs": n_feat, "reduction": 1, "module": "inBlock_t"},
                             {"num_chs": 2 * n_feat, "reduction": 2, "module": "encoder_first"},
                             {"num_chs": 4 * n_feat, "reduction": 4, "module": "encoder_second"}]

    def encode(self, x):
        f1 = self.inBlock_t(x)
        f2 = self.encoder_first(f1)
        return [f1, f2, self.encoder_second(f2)]

    def forward(self, x):
        return self.encode(x)


class STDANetPPEncoder(_STDANetPPArch):
    """STDANet++ of the authors (blocks/stdanetpp.py) with encode(): the per-frame feature extractor (two stride-2
    3-D convs and one Swin group, mid_channels at 1/4), before the flow and the propagation. The recurrent network
    needs every module, so the encoder is the authors' class itself and the full network (net.py, STDANetPP) adds
    the test procedure; dbis.load_encoder loads all weights for it."""

    def __init__(self, mid_channels=144, num_blocks=3, **kw):
        super().__init__(mid_channels=mid_channels, num_blocks=num_blocks, **kw)
        self.feature_info = [{"num_chs": mid_channels, "reduction": 4, "module": "feat_extract"}]

    def encode(self, lqs):
        """lqs (b, t, 3, h, w), h and w multiples of 16 -> [(b, t, mid_channels, h/4, w/4)]."""
        return [self.feat_extract(lqs)]
