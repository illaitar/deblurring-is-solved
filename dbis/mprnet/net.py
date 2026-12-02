"""The full network of MPRNet (three stages: 4 patches, 2 patches, whole frame) and fold(). See __init__.py.
dbisf-MPRNet is the same class with fast=True (blocks/fast.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FP
from .blocks.cab import CAB, conv
from .blocks.orsnet import ORSNet
from .blocks.sam import SAM
from .blocks.unet import Decoder, Encoder
from .encoder import MPRNetEncoder


class MPRNet(Restorer, MPRNetEncoder):
    """MPRNet of the authors' deblurring release (n_feat 96, U-Net +48, ORSNet +32, 8 CABs per ORB).
    forward(x [B, 3, H, W] in [0, 1]) -> the stage-3 image, as the authors' test.py; any H, W (replicate-padded to a
    multiple of 8 inside, as the benchmark adapter does, and cropped back). Default preset: whole frame, fp16 autocast
    (the precision the benchmark chose for this method, results/MPRNet/meta.json).
    fast=True (dbisf-MPRNet): the same weights run by blocks/fast.py (patches batched, 1x1 convs merged and moved before
    the upsampling, channels_last, image path in 8 channels); fast_setup() builds its buffers (restore() calls it)."""
    kind = "image"
    train_checkpoint = ("CAB",)

    def __init__(self, in_c=3, out_c=3, n_feat=96, scale_unetfeats=48, scale_orsnetfeats=32, num_cab=8, kernel_size=3,
                 reduction=4, bias=False, fast=False):
        super().__init__(in_c, n_feat, scale_unetfeats, kernel_size, reduction, bias)
        self.fast = fast
        act, k, r = self.act, kernel_size, reduction
        self.shallow_feat2 = nn.Sequential(conv(in_c, n_feat, k, bias=bias), CAB(n_feat, k, r, bias, act))
        self.shallow_feat3 = nn.Sequential(conv(in_c, n_feat, k, bias=bias), CAB(n_feat, k, r, bias, act))
        self.stage1_decoder = Decoder(n_feat, k, r, act, bias, scale_unetfeats)
        self.stage2_encoder = Encoder(n_feat, k, r, act, bias, scale_unetfeats, csff=True)
        self.stage2_decoder = Decoder(n_feat, k, r, act, bias, scale_unetfeats)
        self.stage3_orsnet = ORSNet(n_feat, scale_orsnetfeats, k, r, act, bias, scale_unetfeats, num_cab)
        self.sam12 = SAM(n_feat, kernel_size=1, bias=bias)
        self.sam23 = SAM(n_feat, kernel_size=1, bias=bias)
        self.concat12 = conv(n_feat * 2, n_feat, k, bias=bias)
        self.concat23 = conv(n_feat * 2, n_feat + scale_orsnetfeats, k, bias=bias)
        self.tail = conv(n_feat + scale_orsnetfeats, out_c, k, bias=bias)

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16")

    def stages(self, x3):
        """x3 already padded -> [stage-3 image, stage-2 image, stage-1 image] (the authors' forward)."""
        H, W = x3.shape[-2:]
        h, w = int(H / 2), int(W / 2)
        top, bot = x3[:, :, :h], x3[:, :, h:]
        quads = [top[..., :w], top[..., w:], bot[..., :w], bot[..., w:]]
        f1 = [self.stage1_encoder(self.shallow_feat1(q)) for q in quads]
        f1_top = [torch.cat(kv, 3) for kv in zip(f1[0], f1[1])]
        f1_bot = [torch.cat(kv, 3) for kv in zip(f1[2], f1[3])]
        r1_top, r1_bot = self.stage1_decoder(f1_top), self.stage1_decoder(f1_bot)
        s_top, img1_top = self.sam12(r1_top[0], top)
        s_bot, img1_bot = self.sam12(r1_bot[0], bot)
        img1 = torch.cat([img1_top, img1_bot], 2)
        x2_top = self.concat12(torch.cat([self.shallow_feat2(top), s_top], 1))
        x2_bot = self.concat12(torch.cat([self.shallow_feat2(bot), s_bot], 1))
        f2_top = self.stage2_encoder(x2_top, f1_top, r1_top)
        f2_bot = self.stage2_encoder(x2_bot, f1_bot, r1_bot)
        f2 = [torch.cat(kv, 2) for kv in zip(f2_top, f2_bot)]
        r2 = self.stage2_decoder(f2)
        s3, img2 = self.sam23(r2[0], x3)
        x = self.concat23(torch.cat([self.shallow_feat3(x3), s3], 1))
        x = self.stage3_orsnet(x, f2, r2)
        return [self.tail(x) + x3, img2, img1]

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        if self.fast:
            xp = F.pad(xp, (0, 0, 0, 0, 0, FP.IMG_CH - xp.shape[1])).contiguous(memory_format=torch.channels_last)
            return FP.stage3(self, xp)[:, :3, :h, :w]
        return self.stages(xp)[0][..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py): the stage-3 image (the authors also supervise stages 1 and 2: self.stages)."""
        return self(x)

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def fast_setup(self):
        if self.fast and not getattr(self, "_fast_ready", False):
            FP.setup(self)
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
        # read, stays HWC) and comes back the same way; the 8-bit conversion runs on the GPU. Same values as the base path.
        hwc = frames.movedim(-3, -1)
        g = hwc.to(dev).movedim(-1, -3) if hwc.is_contiguous() else frames.to(dev)
        y = super().restore(g, **kw)
        return y.movedim(-3, -1).contiguous().to(frames.device).movedim(-1, -3)


def fold(sd):
    """The authors' checkpoint (key "state_dict" of model_deblurring.pth) -> our state dict: the same names
    ("module." stripped if present), plus act.weight for the shared PReLU (the same tensor as in every CAB)."""
    out = {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
    out["act.weight"] = out["shallow_feat1.1.body.1.weight"].clone()
    return out
