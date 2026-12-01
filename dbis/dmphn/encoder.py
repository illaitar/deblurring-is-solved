"""The encoder of DMPHN-1-2-4: the three level encoders (encoder_lv1..3). The full network (net.py) subclasses it, so
the weights keep the names encoder_lv1.*, encoder_lv2.*, encoder_lv3.*."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.coder import Encoder


class DMPHNEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [level-3 features of the four patches, stitched: 128 ch at 1/4].
    The features of levels 2 and 1 depend on the decoders, so the encoder alone gives level 3 only."""
    mult = 8

    def __init__(self, **_):
        super().__init__()
        self.encoder_lv1, self.encoder_lv2, self.encoder_lv3 = Encoder(), Encoder(), Encoder()
        self.feature_info = [{"num_chs": 128, "reduction": 4, "module": "encoder_lv3"}]

    def _lv3(self, x):
        """x padded and shifted by -0.5 -> top half, bottom half, level-3 features of the top and bottom halves."""
        h, w = x.shape[2], x.shape[3]
        top, bot = x[:, :, : h // 2], x[:, :, h // 2:]
        f3t = torch.cat((self.encoder_lv3(top[..., : w // 2]), self.encoder_lv3(top[..., w // 2:])), 3)
        f3b = torch.cat((self.encoder_lv3(bot[..., : w // 2]), self.encoder_lv3(bot[..., w // 2:])), 3)
        return top, bot, f3t, f3b

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") - 0.5
        _, _, f3t, f3b = self._lv3(x)
        return [torch.cat((f3t, f3b), 2)]
