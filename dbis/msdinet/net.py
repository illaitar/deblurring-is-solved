"""The full MSDI-Net (two-stage HINet-style U-Net with degradation injection) and fold(). See __init__.py."""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.spade import SPADEResnetBlock1
from .blocks.unet import SAM, UNetConvBlock, UNetUpBlock
from .encoder import MSDINetEncoder


class MSDINet(Restorer, MSDINetEncoder):
    """grids=None: the whole frame, replicate-padded to a multiple of 16 (the benchmark's "MSDI-Net" row).
    grids=256: the authors' test protocol (MSDINet-Test.yml val grids, crop_size 256; BasicSR
    ImageRestorationModel.grids): overlapping 256x256 tiles with adaptive steps, all tiles of a frame in one call,
    averaged where they overlap (the "MSDI-Net_tiled" row). forward(x [B, 3, H, W] in [0, 1]) -> the stage-2 output.
    fast=True (dbisf): the same weights through blocks/fast.py (float16 except the degradation encoder, merged SPADE
    convs, conv_4 not built); prepare_fast() casts the weights once (done on the first forward otherwise); inference
    only. fast_prior / fast_dtype choose the precisions (fp32 / bf16 / fp16)."""
    kind = "image"
    train_checkpoint = ("UNetConvBlock", "SPADEResnetBlock1")

    def __init__(self, in_chn=3, wf=64, depth=5, relu_slope=0.2, hin_position_left=0, hin_position_right=4,
                 grids=None, fast=False, fast_dtype="fp16", fast_prior="fp32", fast_up=None):
        super().__init__(in_chn, wf, depth, relu_slope, hin_position_left, hin_position_right)
        self.grids = grids
        self.fast, self.fast_cfg = fast, (fast_dtype, fast_prior, fast_up)
        self.conv_02 = nn.Conv2d(in_chn, wf, 3, 1, 1)
        self.down_path_2 = nn.ModuleList()
        self.ad1_list = nn.ModuleList()
        prev = wf
        for i in range(depth):
            hin = hin_position_left <= i <= hin_position_right
            down = i + 1 < depth
            self.down_path_2.append(UNetConvBlock(prev, 2 ** i * wf, down, relu_slope, use_csff=down, use_HIN=hin))
            if down:
                self.ad1_list.append(SPADEResnetBlock1(2 ** i * wf, 2 ** i * wf, label_nc=2 ** i * wf))
            prev = 2 ** i * wf
        self.up_path_1, self.up_path_2 = nn.ModuleList(), nn.ModuleList()
        for n in range(1, 7):
            setattr(self, f"skip_conv_{n}", nn.ModuleList())
        for i in reversed(range(depth - 1)):
            c = 2 ** i * wf
            self.up_path_1.append(UNetUpBlock(prev, c, relu_slope))
            self.up_path_2.append(UNetUpBlock(prev, c, relu_slope))
            for n in range(1, 7):
                getattr(self, f"skip_conv_{n}").append(UNetConvBlock(c, c, False, relu_slope, use_HIN=True))
            prev = c
        self.sam12 = SAM(prev)
        self.cat12 = nn.Conv2d(prev * 2, prev, 1, 1, 0)
        self.last = nn.Conv2d(prev, in_chn, 3, 1, 1, bias=True)
        if fast:
            for m in self.modules():
                if isinstance(m, UNetConvBlock):
                    del m.conv_4
            self._register_load_state_dict_pre_hook(_drop_conv4)

    @torch.compiler.disable
    def prepare_fast(self):
        """dbisf: cast the weights once (blocks/fast.py prepare); call after loading the weights."""
        d, p, u = self.fast_cfg
        fastpath.prepare(self, fastpath.DT[d], p, u)
        return self

    def _compile(self, mode):
        if self.fast and not getattr(self, "_prepared", False):
            self.prepare_fast()
        super()._compile(mode)

    def net(self, image):
        """The authors' msdi_net.forward()[-1] on an input whose sides are multiples of 16."""
        if self.fast:
            if not getattr(self, "_prepared", False):
                self.prepare_fast()
            return fastpath.net(self, image)
        encs, x1, latents = self.encode(image)
        decs = []
        for i, up in enumerate(self.up_path_1):
            t = self.skip_conv_1[i](encs[-i - 1])
            t = self.skip_conv_3[i](self.ad1_list[-1 - i](t, latents[-1 - i]))
            x1 = up(x1, t)
            decs.append(x1)
        sam_feature, _ = self.sam12(x1, image)
        x2 = self.cat12(torch.cat([self.conv_02(image), sam_feature], dim=1))
        blocks = []
        for i, down in enumerate(self.down_path_2):
            if i + 1 < self.depth:
                x2, x2_up = down(x2, encs[i], decs[-i - 1])
                blocks.append(x2_up)
            else:
                x2 = down(x2)
        for i, up in enumerate(self.up_path_2):
            t = self.skip_conv_2[i](blocks[-i - 1])
            t = self.skip_conv_6[i](self.skip_conv_5[i](self.skip_conv_4[i](t)))
            x2 = up(x2, t)
        return self.last(x2) + image

    def _whole(self, x):
        h, w = x.shape[-2:]
        if h % 16 or w % 16:
            x = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate")
        return self.net(x)[..., :h, :w]

    def _grids(self, x, cs):
        """BasicSR grids() / grids_inverse() for one image (1, 3, H, W)."""
        _, _, h, w = x.shape
        nr, nc = (h - 1) // cs + 1, (w - 1) // cs + 1
        sj = cs if nc == 1 else math.ceil((w - cs) / (nc - 1) - 1e-8)
        si = cs if nr == 1 else math.ceil((h - cs) / (nr - 1) - 1e-8)
        parts, idx = [], []
        i, last_i = 0, False
        while i < h and not last_i:
            j = 0
            if i + cs >= h:
                i, last_i = h - cs, True
            last_j = False
            while j < w and not last_j:
                if j + cs >= w:
                    j, last_j = w - cs, True
                parts.append(x[:, :, i:i + cs, j:j + cs])
                idx.append((i, j))
                j += sj
            i += si
        out = self.net(torch.cat(parts, 0))
        preds = x.new_zeros(1, out.shape[1], h, w)
        cnt = x.new_zeros(1, 1, h, w)
        for k, (i, j) in enumerate(idx):
            preds[0, :, i:i + cs, j:j + cs] += out[k]
            cnt[0, 0, i:i + cs, j:j + cs] += 1.0
        return preds / cnt

    def forward(self, x):
        cs = self.grids
        if not cs or x.shape[-2] < cs or x.shape[-1] < cs:
            return self._whole(x)
        return torch.cat([self._grids(x[b:b + 1], cs) for b in range(x.shape[0])], 0)

    def train_forward(self, x):
        return self.net(x)


def _drop_conv4(sd, prefix, *_):
    """fast=True: the unused conv_4 weights of the checkpoint are not loaded."""
    for k in [k for k in sd if k.startswith(prefix) and ".conv_4." in k]:
        del sd[k]


_DROP = re.compile(r"^(net_prior\.(fc_[01]|layer8_[12]|layer9_[12])\.|ad1_list\.\d\.(conv_1|norm_1)\.|"
                   r"ad1_list\.\d\.norm_0\.param_free_norm\.)")


def fold(sd):
    """The authors' msdi_net.pth -> the state dict of MSDINet. Spectral norms are folded as torch evaluates them in eval
    mode (weight_orig / (u . W v), no power iteration); dropped: the 82 keys of layers absent from the released code
    (the adapter drops the same) and the unused BatchNorm buffers of SPADE1."""
    if "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]
    out = {}
    for k, v in sd.items():
        if _DROP.match(k) or k.endswith(("weight_u", "weight_v")):
            continue
        if k.endswith("weight_orig"):
            p = k[:-len("weight_orig")]
            w = v.double()
            u, vv = sd[p + "weight_u"].double(), sd[p + "weight_v"].double()
            sigma = torch.dot(u, torch.mv(w.reshape(w.shape[0], -1), vv))
            out[p + "weight"] = (w / sigma).float().contiguous()
        else:
            out[k] = v.float().contiguous()
    return out
