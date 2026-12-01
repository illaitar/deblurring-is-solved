"""The full network of SFNet (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the authors'
checkpoint -> our state dict: the names are the authors', so it only converts to float32). See dbis/sfnet/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.layers import BasicConv
from .blocks.stages import DBlock
from .encoder import SFNetEncoder


class SFNet(Restorer, SFNetEncoder):
    """Three-scale U-Net of ResBlocks with frequency-split filters. tlc=False: global pooling (the authors' mode 'train',
    leaderboard row SFNet); tlc=True: local mean windows of base 80 (the authors' test mode for GOPRO, row SFNet_TLC).
    forward(x [B, 3, H, W] in [0, 1]) -> the full-resolution output (the authors' outputs[2]); the input is
    replicate-padded to a multiple of 8 and cropped back, as the benchmark adapter does. Default precision fp16
    (autocast), as the benchmark ran both rows."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, num_res=16, base_channel=32, tlc=False, precision="fp16"):
        super().__init__(num_res, base_channel, tlc)
        c = base_channel
        self.precision = precision
        self.Decoder = nn.ModuleList([DBlock(c * 4, num_res, tlc), DBlock(c * 2, num_res, tlc), DBlock(c, num_res, tlc)])
        self.Convs = nn.ModuleList([
            BasicConv(c * 4, c * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(c * 2, c, kernel_size=1, relu=True, stride=1),
        ])
        self.ConvsOut = nn.ModuleList([
            BasicConv(c * 4, 3, kernel_size=3, relu=False, stride=1),
            BasicConv(c * 2, 3, kernel_size=3, relu=False, stride=1),
        ])

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward_all(self, x):
        """x already padded -> [1/4, 1/2, 1/1] outputs (the authors' list; training uses all three)."""
        res1, res2, z, x_2, x_4 = self.encode(x)
        z = self.Decoder[0](z)
        o4 = self.ConvsOut[0](z) + x_4
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], dim=1)))
        o2 = self.ConvsOut[1](z) + x_2
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], dim=1)))
        return [o4, o2, self.feat_extract[5](z) + x]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.forward_all(self._pad8(x))[2][..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "model" of GOPRO.pkl) -> ours (same names; BatchNorm buffers kept)."""
    return {k: v.float().contiguous() if v.is_floating_point() else v for k, v in sd.items()}
