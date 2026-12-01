"""The full network of MSSNet: MSSNet (the encoder of encoder.py, then the last decoder D3_3 and tail3_3; restore()
of dbis/restore.py) and fold() (the authors' checkpoint -> the state dict of MSSNet). See dbis/mssnet/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.resblock import conv
from .blocks.unet import Decoder
from .encoder import MSSNetEncoder

# tails the authors build but their eval forward never calls (deep supervision of training)
UNUSED = ("tail1_1.", "tail2_1.", "tail2_2.", "tail3_1.", "tail3_2.")


def _round_width(c):
    """dbisf default channel width of a U-Net level: the next multiple of 8, and of 16 above 32 (cuDNN's fast float16
    kernels); widths of 20 and below are kept (padding them costs more than it saves)."""
    if c <= 20:
        return c
    m = 16 if c > 32 else 8
    return -(-c // m) * m


class MSSNet(Restorer, MSSNetEncoder):
    """Multi-scale-stage network. Defaults: MSSNet (wf 54, scale = vscale = 42); MSSNet-small: wf 20, scale 40.
    forward(x) takes [B, 3, H, W] in [0, 1], replicate-padded to a multiple of 8 inside (as the benchmark adapter
    pads) and cropped back. restore() defaults: whole frame, fp16 autocast (the benchmark's precision).
    fast=True (dbisf): the same weights through blocks/fast.py (zero-padded channel widths `fast_widths`, weights
    prepared once per precision in channels_last, 1x1 convs moved to the coarse side of bilinear resizes); inference
    only."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, wf=54, scale=42, vscale=42, kernel_size=3, bias=False, fast=False, fast_widths=None):
        super().__init__(wf, scale, vscale, kernel_size, bias)
        act = self.shallow_feat1[1].body[1]
        self.D3_3 = Decoder(wf, scale, vscale, kernel_size, act, bias)
        self.tail3_3 = conv(wf, 3, kernel_size, bias)
        self.c_levels = (wf, wf + scale, wf + scale + vscale)
        self.fast = fast
        self.fast_widths = tuple(fast_widths) if fast_widths else tuple(_round_width(c) for c in self.c_levels)
        if fast and (bias or kernel_size != 3):
            raise ValueError("fast=True supports the released configuration (bias=False, kernel_size=3)")

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype, self.fast_widths))
        return getattr(self, name)

    def _fast_weights(self, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1], None)
        return fw if fw is not None else self.prepare_fast(dt)

    def _compile(self, mode):
        if self.fast:                 # the weights first: no graph break in the compiled forward
            self.prepare_fast(torch.float16)
            self.prepare_fast(torch.float32)
        super()._compile(mode)

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        if self.fast:
            return fastpath.forward(self._fast_weights(x), xp.float())[..., :h, :w]
        d = self.D3_3(self.encode(xp))
        return (self.tail3_3(d[0]) + xp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (model_03000E.pt / model_00100E.pt) -> MSSNet's: the unused
    training tails are dropped, every other tensor is kept as it is. Takes the whole checkpoint or its
    "model_state_dict"."""
    sd = sd.get("model_state_dict", sd)
    out = {}
    for k, v in sd.items():
        k = k[len("module."):] if k.startswith("module.") else k
        if not k.startswith(UNUSED):
            out[k] = v.float().contiguous()
    return out
