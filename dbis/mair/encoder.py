"""The encoder of MaIRUNet: patch embedding, encoder levels 1-3 with their downsamplings and the latent level. The full
network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.nss import nss_ids
from .blocks.vssblock import Downsample, OverlapPatchEmbed, VSSBlock


def _level(n, c, d_state, ssm_ratio, mlp_ratio):
    return nn.ModuleList([VSSBlock(c, d_state, ssm_ratio, mlp_ratio) for _ in range(n)])


class MaIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, after the latent blocks)]
    as maps [B, C, h, w], for the input replicate-padded to a multiple of 8."""
    mult = 8

    def __init__(self, inp_channels=3, dim=48, num_blocks=(4, 6, 6, 8), ssm_ratio=2.0, flp_ratio=4.0, mlp_ratio=1.5,
                 scan_len=4, **_):
        super().__init__()
        self.dim, self.scan_len = dim, scan_len
        s = 4                                                      # base_d_state
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = _level(num_blocks[0], dim, s, ssm_ratio, flp_ratio)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _level(num_blocks[1], dim * 2, s * 2, ssm_ratio, mlp_ratio)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _level(num_blocks[2], dim * 4, s * 4, ssm_ratio, mlp_ratio)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _level(num_blocks[3], dim * 8, s * 8, ssm_ratio, mlp_ratio)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]
        self._ids = {}

    def ids(self, h, w, device):
        """NSS scan / inverse ids at h x w (the authors rebuild them every eval call; cached here per size)."""
        fast = getattr(self, "fast", False)
        key = (h, w, str(device), fast)
        if key not in self._ids:
            xs, inv = nss_ids(h, w, self.scan_len)
            # dbisf: the scan order alone as (K, L) int32 (the Triton op scatters along it, no inverse needed)
            self._ids[key] = xs.reshape(xs.shape[0], -1).int().contiguous().to(device) if fast else                 (xs.to(device), inv.to(device))
        return self._ids[key]

    def encode(self, inp, lv=None):
        """inp already padded to a multiple of 8 -> token tensors (B, h*w, C) of the 4 levels and the level ids."""
        B, C, H, W = inp.shape
        if lv is None:
            lv = [self.ids(H >> i, W >> i, inp.device) for i in range(4)]
        x1 = self.patch_embed(inp)
        for blk in self.encoder_level1:
            x1 = blk(x1, lv[0], [H, W])
        x2 = self.down1_2(x1, H, W)
        for blk in self.encoder_level2:
            x2 = blk(x2, lv[1], [H // 2, W // 2])
        x3 = self.down2_3(x2, H // 2, W // 2)
        for blk in self.encoder_level3:
            x3 = blk(x3, lv[2], [H // 4, W // 4])
        x4 = self.down3_4(x3, H // 4, W // 4)
        for blk in self.latent:
            x4 = blk(x4, lv[3], [H // 8, W // 8])
        return [x1, x2, x3, x4], lv

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        H, W = x.shape[-2:]
        feats, _ = self.encode(x)
        return [f.transpose(1, 2).reshape(f.shape[0], -1, H >> i, W >> i) for i, f in enumerate(feats)]
