"""The full networks of DGUNet: DGUNet (stages 2-6 share one Basic_block, the authors' DGUNet.py) and DGUNetPlus
(seven parameter-independent stages, DGUNet_plus.py), plus fold(). See dbis/dgunet/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.common import IMG_CH, SAM, conv, mergeblock, pad_conv
from .blocks.unet import Decoder, Encoder
from .encoder import DGUNetEncoder


class Basic_block(nn.Module):        # noqa: N801 (the authors' name; weight keys basic.*)
    """One unfolding stage: gradient step (phi_1, phit_1, r1) then the proximal U-Net with merge + SAM."""

    def __init__(self, owner, n_feat, scale_unetfeats, kernel_size, reduction, bias, concat12=True):
        super().__init__()
        self.phi_1 = owner._resblock()
        self.phit_1 = owner._resblock()
        self.shallow_feat2 = owner._shallow(n_feat, kernel_size, reduction, bias, act=nn.PReLU())   # its own act, as the authors
        self.stage2_encoder = Encoder(n_feat, scale_unetfeats, csff=True, depth=4)
        self.stage2_decoder = Decoder(n_feat, scale_unetfeats, depth=4)
        self.sam23 = SAM(n_feat, kernel_size=1, bias=bias)
        self.r1 = nn.Parameter(torch.full((1,), 0.5))
        if concat12:                       # unused in forward, kept in dbis (it is in the weights); dbisf drops it
            self.concat12 = conv(n_feat * 2, n_feat, kernel_size, bias=bias)
        self.merge12 = mergeblock(n_feat, 3, True)

    def forward(self, img, stage1_img, feat1, res1, x2_samfeats):
        x2_img = stage1_img - self.r1 * self.phit_1(self.phi_1(stage1_img) - img)
        x2_cat = self.merge12(self.shallow_feat2(x2_img), x2_samfeats)
        feat2, feat_fin2 = self.stage2_encoder(x2_cat, feat1, res1)
        res2 = self.stage2_decoder(feat_fin2, feat2)
        x3_samfeats, stage2_img = self.sam23(res2[-1], x2_img)
        return x3_samfeats, stage2_img, feat2, res2


class _Fast:
    """dbisf (fast=True): the same network and weights, run in float16 autocast (mergeblock's projection and the
    instance-norm statistics in float32, the image path x - r phi^T(phi x - y) in float32), channels_last, the image
    path in IMG_CH = 8 channels (RGB + zeros: the convs into and out of it get zero-padded weights), SAM's two 1x1 convs
    and csff's phi / gamma as single convs; fast_setup() builds those (restore() calls it)."""

    def _defaults(self):
        d = super()._defaults()
        if self.fast:
            d["precision"] = "fp16"
        return d

    @torch.no_grad()
    def fast_setup(self):
        if not self.fast or getattr(self, "_fast_ready", False):
            return self
        for name, m in self.named_modules():
            if name.split(".")[-1].startswith("shallow_feat"):
                pad_conv(m[0], cin=IMG_CH)
        pad_conv(self.tail, cout=IMG_CH)
        for m in self.modules():
            if m is not self and hasattr(m, "fast_setup"):
                m.fast_setup()
            elif hasattr(type(m), "fast"):
                m.fast = True
        self.to(memory_format=torch.channels_last)
        self._fast_ready = True
        return self

    def restore(self, frames, **kw):
        if not self.fast:
            return super().restore(frames, **kw)
        self.fast_setup()
        dev = next(self.parameters()).device
        if frames.device == dev or frames.dim() != 3:
            return super().restore(frames, **kw)
        # dbisf: one image on another device (the CPU) goes over in one contiguous copy (an HWC view, as images are
        # read, stays HWC) and comes back the same way; the 8-bit conversion runs on the GPU. Same values as the base
        # path (clips keep the base path: moved piece by piece).
        hwc = frames.movedim(-3, -1)
        g = hwc.to(dev).movedim(-1, -3) if hwc.is_contiguous() else frames.to(dev)
        y = super().restore(g, **kw)
        return y.movedim(-3, -1).contiguous().to(frames.device).movedim(-1, -3)

    def _in(self, x):
        if not self.fast:
            return x
        return F.pad(x, (0, 0, 0, 0, 0, IMG_CH - x.shape[1])).contiguous(memory_format=torch.channels_last)

    def _out(self, y):
        return y[:, :3] if self.fast else y


class DGUNet(_Fast, Restorer, DGUNetEncoder):
    """DGUNet (Mou et al., CVPR 2022), deblurring release: 7 stages, stages 2-6 one shared Basic_block (depth=5 calls).
    forward(x [B, 3, H, W] in [0, 1]) -> the last stage's image (the authors' restored[0]); replicate pad to 8 inside
    (as the benchmark adapter pads) and crop back. restore() defaults: whole frame, fp32."""
    kind = "image"
    train_checkpoint = ("UNetConvBlock",)

    def __init__(self, n_feat=80, scale_unetfeats=48, scale_orsnetfeats=32, kernel_size=3, reduction=4, bias=False,
                 depth=5, fast=False):
        super().__init__(n_feat, scale_unetfeats, kernel_size, reduction, bias)
        self.depth, self.fast = depth, fast
        self.basic = Basic_block(self, n_feat, scale_unetfeats, kernel_size, reduction, bias, concat12=not fast)
        self.shallow_feat7 = self._shallow(n_feat, kernel_size, reduction, bias)
        self.stage1_decoder = Decoder(n_feat, scale_unetfeats, depth=4)
        self.sam12 = SAM(n_feat, kernel_size=1, bias=bias)
        self.phi_6 = self._resblock()
        self.phit_6 = self._resblock()
        self.r6 = nn.Parameter(torch.full((1,), 0.5))
        self.concat67 = conv(n_feat * 2, n_feat + scale_orsnetfeats, kernel_size, bias=bias)
        self.tail = conv(n_feat + scale_orsnetfeats, 3, kernel_size, bias=bias)

    def stages(self, img):
        """All stage outputs, last first (the authors' return value)."""
        x1_img, feat1, feat_fin1 = self.stage1(img)
        res1 = self.stage1_decoder(feat_fin1, feat1)
        x2_samfeats, simg = self.sam12(res1[-1], x1_img)
        res = [simg]
        for _ in range(self.depth):
            x2_samfeats, simg, feat1, res1 = self.basic(img, simg, feat1, res1, x2_samfeats)
            res.append(simg)
        x7_img = simg - self.r6 * self.phit_6(self.phi_6(simg) - img)
        x7_cat = self.concat67(torch.cat([self.shallow_feat7(x7_img), x2_samfeats], 1))
        res.append(self.tail(x7_cat) + img)
        return res[::-1]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self._out(self.stages(self.pad(self._in(x), self.mult))[0][..., :h, :w])

    def train_forward(self, x):
        return self(x)


class DGUNetPlus(_Fast, Restorer, DGUNetEncoder):
    """DGUNet+ : seven stages with their own parameters (n_feat 96). Same call as DGUNet."""
    kind = "image"
    train_checkpoint = ("UNetConvBlock",)

    def __init__(self, n_feat=96, scale_unetfeats=48, kernel_size=3, reduction=4, bias=False, fast=False):
        super().__init__(n_feat, scale_unetfeats, kernel_size, reduction, bias)
        self.fast = fast
        for i in range(2, 8):
            setattr(self, f"shallow_feat{i}", self._shallow(n_feat, kernel_size, reduction, bias))
        for i in range(1, 7):
            setattr(self, f"phi_{i}", self._resblock())
            setattr(self, f"phit_{i}", self._resblock())
            setattr(self, f"r{i}", nn.Parameter(torch.full((1,), 0.5)))
        self.stage1_decoder = Decoder(n_feat, scale_unetfeats, depth=4)
        for i in range(2, 7):
            setattr(self, f"stage{i}_encoder", Encoder(n_feat, scale_unetfeats, csff=True, depth=4))
            setattr(self, f"stage{i}_decoder", Decoder(n_feat, scale_unetfeats, depth=4))
        for i in range(1, 7):
            setattr(self, f"sam{i}{i + 1}", SAM(n_feat, kernel_size=1, bias=bias))
            setattr(self, f"merge{i}{i + 1}", mergeblock(n_feat, 3, True))
        self.tail = conv(n_feat, 3, kernel_size, bias=bias)

    def stages(self, img):
        x_img, feat, feat_fin = self.stage1(img)
        res = self.stage1_decoder(feat_fin, feat)
        samf, simg = self.sam12(res[-1], x_img)
        outs = [simg]
        for i in range(2, 8):
            x_img = simg - getattr(self, f"r{i - 1}") * getattr(self, f"phit_{i - 1}")(getattr(self, f"phi_{i - 1}")(simg) - img)
            x_cat = getattr(self, f"merge{i - 1}{i}")(getattr(self, f"shallow_feat{i}")(x_img), samf)
            if i == 7:
                outs.append(self.tail(x_cat) + img)
                break
            feat, feat_fin = getattr(self, f"stage{i}_encoder")(x_cat, feat, res)
            res = getattr(self, f"stage{i}_decoder")(feat_fin, feat)
            samf, simg = getattr(self, f"sam{i}{i + 1}")(res[-1], x_img)
            outs.append(simg)
        return outs[::-1]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self._out(self.stages(self.pad(self._in(x), self.mult))[0][..., :h, :w])

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "state_dict" of DGUNet.pth / DGUNet_plus.pth) -> ours: the same keys. The authors
    share one PReLU between all CABs and one between all ResBlocks; a strict load writes every alias into the one
    tensor, so the value that counts is the last alias in key order. fold() writes that value under every alias."""
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    out = dict(sd)
    groups = {"cab": [k for k in sd if k.startswith("shallow_feat") and k.endswith(".1.body.1.weight")],
              "res": [k for k in sd if k.endswith("body.1.weight") and k.split(".")[-4].startswith("phi")]}
    for keys in groups.values():
        if keys:
            last = sd[keys[-1]]
            for k in keys:
                out[k] = last
    return {k: v.float().contiguous() for k, v in out.items()}
