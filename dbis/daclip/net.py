"""The full DA-CLIP restoration model: the DA-CLIP image encoder (CLIP ViT-B/32 + controller), the ConditionalUNet
(encoder.py, then the middle and the up stages) and the IR-SDE posterior sampler; fold() maps the authors' two
checkpoints to its state dict. See dbis/daclip/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.clip_vit import VisionTransformer
from .blocks.irsde import IRSDE
from .blocks.pil_resize import clip_input
from .blocks.spatial_transformer import SpatialTransformer
from .blocks.unet_parts import LinearAttention, PreNorm, ResBlock, Residual, Upsample, default_conv
from .encoder import DACLIPEncoder


class DACLIP(Restorer, DACLIPEncoder):
    """forward(x [B, 3, H, W] in [0, 1]) -> the restored frame: replicate-pad to 16, CLIP image and degradation
    context of the 224 crop (computed under float16 autocast on CUDA, as the authors' test.py does), IR-SDE noisy
    state of the frame (max_sigma 50/255, drawn on the CPU), T = 100 posterior steps of the ConditionalUNet, crop.
    The sampler is stochastic: seed (default 0, the benchmark preset) reseeds torch before every frame; seed=None
    leaves the generators alone."""
    kind = "image"
    train_checkpoint = ("ResBlock", "SpatialTransformer")

    def __init__(self, in_nc=3, out_nc=3, nf=64, ch_mult=(1, 2, 4, 8), context_dim=512, max_sigma=50, T=100,
                 eps=0.005, seed=0):
        super().__init__(in_nc, nf, ch_mult, context_dim)
        time_dim = nf * 4
        self.ups = nn.ModuleList()
        m = [1] + list(ch_mult)
        for i in range(self.depth):
            di, do = nf * m[i], nf * m[i + 1]
            att = LinearAttention(do) if i < 3 else SpatialTransformer(do, do // 32, 32, depth=1,
                                                                        context_dim=context_dim)
            self.ups.insert(0, nn.ModuleList([
                ResBlock(do + di, do, time_dim), ResBlock(do + di, do, time_dim), Residual(PreNorm(do, att)),
                Upsample(do, di) if i != 0 else default_conv(do, di)]))
        mid = nf * m[-1]
        self.mid_block1 = ResBlock(mid, mid, time_dim)
        self.mid_attn = Residual(PreNorm(mid, SpatialTransformer(mid, mid // 32, 32, depth=1, context_dim=context_dim)))
        self.mid_block2 = ResBlock(mid, mid, time_dim)
        self.final_res_block = ResBlock(nf * 2, nf, time_dim)
        self.final_conv = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.clip_visual = VisionTransformer(control=False)
        self.visual_control = VisionTransformer(control=True)
        self.sde_args = dict(max_sigma=max_sigma, T=T, eps=eps)
        self.seed = seed
        self._sde = None

    def _check(self, o):
        if o["precision"] != "fp32" or o["tile"] is not None:
            raise ValueError("DA-CLIP: whole frame in float32 only (the CLIP part runs under float16 autocast inside)")

    # ---------------------------------------------------------------- parts
    def unet(self, xt, cond, time, text_context=None, image_context=None):
        """ConditionalUNet.forward: the noise estimate at step time."""
        h, x, t, x_, ctx, (H, W) = self.encode(xt, cond, time, text_context, image_context)
        x = self.mid_block1(x, t)
        x = self.mid_attn(x, context=ctx)
        x = self.mid_block2(x, t)
        for b1, b2, attn, up in self.ups:
            x = b1(torch.cat([x, h.pop()], dim=1), t)
            x = b2(torch.cat([x, h.pop()], dim=1), t)
            x = up(attn(x, context=ctx))
        x = self.final_res_block(torch.cat([x, x_], dim=1), t)
        return self.final_conv(x)[..., :H, :W].contiguous()

    def encode_image(self, img):
        """DaCLIP.encode_image(control=True) -> (image context, degradation context)."""
        degra, hiddens = self.visual_control(img)
        return self.clip_visual(img, control=hiddens), degra

    def sde(self, device):
        if self._sde is None or self._sde.device != device:
            self._sde = IRSDE(device=device, **self.sde_args)
        return self._sde

    # ---------------------------------------------------------------- inference
    def forward(self, x):
        return torch.cat([self._one(x[i:i + 1]) for i in range(x.shape[0])])

    def _one(self, x):
        if self.seed is not None:
            torch.manual_seed(self.seed)
        h, w = x.shape[-2:]
        lq = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate").float().contiguous()   # the noise
        # draws follow the memory layout (randn_like): the benchmark feeds contiguous NCHW frames
        img = clip_input(lq)
        with torch.autocast("cuda", dtype=torch.float16, enabled=lq.is_cuda):
            image_ctx, degra_ctx = self.encode_image(img)
        image_ctx, degra_ctx = image_ctx.float(), degra_ctx.float()
        sde = self.sde(lq.device)
        xt = sde.noise_state(lq.cpu()).to(lq.device)
        sde.mu = lq
        for t in reversed(range(1, sde.T + 1)):
            noise = self.unet(xt, lq, float(t), text_context=degra_ctx, image_context=image_ctx)
            xt = sde.posterior_step(xt, noise, t)
        return xt[..., :h, :w]


def fold(unet_sd, clip_sd):
    """universal-ir.pth (ConditionalUNet state dict) + daclip_ViT-B-32.pt (key "state_dict", DDP "module." prefix)
    -> the state dict of DACLIP. Only the image towers of DA-CLIP are kept (module.clip.visual -> clip_visual,
    module.visual_control -> visual_control); the text tower and module.visual (the same tensors as clip.visual) are
    not used at inference."""
    clip_sd = clip_sd.get("state_dict", clip_sd)
    out = {k: v.float().contiguous() for k, v in unet_sd.items()}
    for k, v in clip_sd.items():
        k = k[len("module."):] if k.startswith("module.") else k
        if k.startswith("clip.visual."):
            out["clip_visual." + k[len("clip.visual."):]] = v.float().contiguous()
        elif k.startswith("visual_control."):
            out[k] = v.float().contiguous()
    return out
