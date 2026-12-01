"""The full network of MaIR: MaIRUNet (the encoder of encoder.py, then the decoder and refinement; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> our state dict, same names). See dbis/mair/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.vssblock import Upsample, VSSBlock, to_map, to_tokens
from .encoder import MaIREncoder, _level


class MaIR(Restorer, MaIREncoder):
    """MaIRUNet of test_MaIR_MotionDeblur.yml (dim 48, blocks 4/6/6/8, 4 refinement, ssm 2.0, flp 4.0, mlp 1.5,
    scan_len 4). forward(x [B, 3, H, W] in [0, 1]) replicate-pads to a multiple of 8 (as the benchmark adapter) and
    crops back. Defaults of restore: whole frame, batch 1, fp16 autocast (the benchmark's precision for MaIR).

    fast=True (dbisf-MaIR): every LoSh2D through the Triton NSS scan op (blocks/fast.py: gather, four-way selective scan,
    scatter and the gating's pool in one op, float32 inside), the rest of the network as before; restore(compile=...)
    compiles the network around the op (the scan ids are made outside the compiled part, once per size)."""
    kind = "image"
    train_checkpoint = ("VSSBlock",)

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 ssm_ratio=2.0, flp_ratio=4.0, mlp_ratio=1.5, bias=False, scan_len=4, fast=False):
        super().__init__(inp_channels, dim, num_blocks, ssm_ratio, flp_ratio, mlp_ratio, scan_len)
        self.fast = fast
        s = 4
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = _level(num_blocks[2], dim * 4, s * 4, ssm_ratio, mlp_ratio)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = _level(num_blocks[1], dim * 2, s * 2, ssm_ratio, mlp_ratio)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = _level(num_blocks[0], dim * 2, s * 2, ssm_ratio, mlp_ratio)
        self.refinement = _level(num_refinement_blocks, dim * 2, s * 2, ssm_ratio, mlp_ratio)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        if fast:
            for m in self.modules():
                if isinstance(m, VSSBlock):
                    m.fast = True

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_cbody", None) is None:          # dynamic=None: static first, dynamic after a second size
            object.__setattr__(self, "_cbody", torch.compile(self._body, mode=mode))

    def forward(self, inp_img):
        if not self.fast:
            return self._forward(inp_img)
        h, w = inp_img.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        if ph or pw:
            inp_img = F.pad(inp_img, (0, pw, 0, ph), mode="replicate")
        H, W = inp_img.shape[-2:]
        lv = [self.ids(H >> i, W >> i, inp_img.device) for i in range(4)]
        body = getattr(self, "_cbody", None) or self._body
        return body(inp_img, *lv)[..., :h, :w]

    def _body(self, inp_img, *lv):
        H, W = inp_img.shape[-2:]
        feats, lvs = self.encode(inp_img, list(lv))
        return self._decode(inp_img, feats, lvs, H, W)

    def _forward(self, inp_img):
        h, w = inp_img.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        if ph or pw:
            inp_img = F.pad(inp_img, (0, pw, 0, ph), mode="replicate")
        H, W = inp_img.shape[-2:]
        feats, lv = self.encode(inp_img)
        return self._decode(inp_img, feats, lv, H, W)[..., :h, :w]

    def _decode(self, inp_img, feats, lv, H, W):
        e1, e2, e3, lat = feats
        x = torch.cat([self.up4_3(lat, H // 8, W // 8), e3], 2)
        x = to_tokens(self.reduce_chan_level3(to_map(x, H // 4, W // 4)))
        for blk in self.decoder_level3:
            x = blk(x, lv[2], [H // 4, W // 4])
        x = torch.cat([self.up3_2(x, H // 4, W // 4), e2], 2)
        x = to_tokens(self.reduce_chan_level2(to_map(x, H // 2, W // 2)))
        for blk in self.decoder_level2:
            x = blk(x, lv[1], [H // 2, W // 2])
        x = torch.cat([self.up2_1(x, H // 2, W // 2), e1], 2)
        for blk in self.decoder_level1:
            x = blk(x, lv[0], [H, W])
        for blk in self.refinement:
            x = blk(x, lv[0], [H, W])
        return self.output(to_map(x, H, W)) + inp_img

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (MaIR_MotionDeblur.pth, key "params", or its state dict) -> our state dict (same names)."""
    if "params" in sd:
        sd = sd["params"]
    return {k: v.float().contiguous() for k, v in sd.items()}
