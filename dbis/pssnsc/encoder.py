"""The encoder of PSS-NSC: the shared dense blocks (db) and the per-level layers (lv) that the full network subclasses,
so the weights keep their names. forward() runs the two coarse levels and the encoder of the finest level."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.dense import DenseBlock
from .blocks.tfops import Conv, tf_resize_bilinear

SHARED = (("enc1_2", 32), ("enc2_2", 64), ("enc3_2", 128), ("dec3_2", 128), ("dec2_2", 64), ("dec1_2", 32))


class PSSNSCEncoder(nn.Module):
    """Gray-image network applied to every colour channel (the authors feed the 3 channels as a batch of 3). Dense
    blocks are shared between both uses at a level and across levels (TF AUTO_REUSE); the scale-specific layers carry
    the level index. forward(x [B, 3, H, W]) -> features of the finest level at 1, 1/2, 1/4 with the three colour
    channels' features concatenated (3 x 32, 3 x 64, 3 x 128 channels)."""
    mult = 16

    def __init__(self, n_levels=3, **_):
        super().__init__()
        self.n_levels = n_levels
        self.db = nn.ModuleDict({n: DenseBlock(c) for n, c in SHARED})
        self.lv = nn.ModuleList(nn.ModuleDict(dict(
            enc1_1=Conv(2, 32, 3), enc2_1=Conv(32, 64, 3, 2), enc3_1=Conv(64, 128, 3, 2),
            dec2_3=nn.ConvTranspose2d(128, 64, 4, 2, 1), dec1_3=nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 'SAME' k4 s2
            dec1_0=Conv(32, 1, 3))) for _ in range(n_levels))
        self.feature_info = [{"num_chs": 96, "reduction": 1, "module": "db.enc1_2"},
                             {"num_chs": 192, "reduction": 2, "module": "db.enc2_2"},
                             {"num_chs": 384, "reduction": 4, "module": "db.enc3_2"}]

    def _encode(self, i, blur, pred):
        L, db = self.lv[i], self.db
        c13 = db.enc1_2(db.enc1_2(torch.relu(L.enc1_1(torch.cat([blur, pred], 1)))))
        c23 = db.enc2_2(db.enc2_2(torch.relu(L.enc2_1(c13))))
        c33 = db.enc3_2(db.enc3_2(torch.relu(L.enc3_1(c23))))
        return c13, c23, c33

    def _level(self, i, x, pred):
        h, w = x.shape[-2:]
        sc = 0.5 ** (self.n_levels - 1 - i)
        hi, wi = int(round(h * sc)), int(round(w * sc))
        return tf_resize_bilinear(x, hi, wi), tf_resize_bilinear(pred, hi, wi)

    def _decode(self, i, blur, c13, c23, c33):
        L, db = self.lv[i], self.db
        d31 = db.dec3_2(db.dec3_2(c33))
        d21 = db.dec2_2(db.dec2_2(torch.relu(L.dec2_3(d31)) + c23))
        d11 = db.dec1_2(db.dec1_2(torch.relu(L.dec1_3(d21)) + c13))
        return L.dec1_0(d11) + blur

    def gray_forward(self, x, levels):
        """x [N, 1, H, W], H, W multiples of 16; runs `levels` full levels, returns (pred, blur at the next level)."""
        pred = x
        for i in range(levels):
            blur, pred = self._level(i, x, pred)
            pred = self._decode(i, blur, *self._encode(i, blur, pred))
        return pred

    def forward(self, x):
        b, _, h, w = x.shape
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        g = xp.reshape(b * 3, 1, *xp.shape[-2:])
        pred = self.gray_forward(g, self.n_levels - 1)
        blur, pred = self._level(self.n_levels - 1, g, pred)
        return [f.reshape(b, 3 * f.shape[1], *f.shape[-2:]) for f in self._encode(self.n_levels - 1, blur, pred)]
