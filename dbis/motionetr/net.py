"""The full network of Motion-ETR: MotionETR (offset_net predicts the exposure trajectory, deblur_net is the DMPHN 1-2-4
network whose decoders sample along it) and fold() (the authors' checkpoint -> our state dict, an identity)."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.dmphn import DMPHN_decoder_offset_001
from .encoder import MotionETREncoder


class MotionETR(Restorer, MotionETREncoder):
    """DMPHN_decoder_offset(3, nf=16, n_offset=15, 'quad') of the authors (MANet of deblur_model_MA_offset_pre).
    forward(x [B, 3, H, W] in [0, 1]) -> the restored image, unclamped. Any H, W: replicate-padded to a multiple of 8
    inside and cropped back, as the benchmark adapter runs it (the authors' test pads nothing; GoPro 1280x720 is
    already a multiple of 8). restore() defaults: whole frame, batch 1, fp16 autocast (the benchmark preset).

    fast=True (dbisf): the same weights through blocks/fast.py (Triton deformable convs along the trajectory, the
    patches of a level as one batch, weights prepared once per precision in channels_last, Triton 3x3 and transposed
    convs with fused epilogues in float16; inference only). Same restore() defaults. fast_opts: options of
    fastpath.FastWeights."""
    kind = "image"
    train_checkpoint = ("ResnetBlock_woNorm", "Encoder", "Decoder_offset001")

    def __init__(self, nf=16, n_offset=15, fast=False, fast_opts=None):
        super().__init__(nf, n_offset)
        self.deblur_net = DMPHN_decoder_offset_001()
        self.fast = fast
        self.fast_opts = dict(fast_opts or {})

    def _defaults(self):        # the benchmark preset: whole frame, batch 1, fp16 autocast (its meta.json precision)
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it before torch.compile so the compiled forward has no graph break)."""
        name = "fast_" + str(dtype).split(".")[-1]
        if getattr(self, name, None) is None:
            self.add_module(name, fastpath.FastWeights(self, dtype, **self.fast_opts))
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
            return fastpath.forward(self._fast_weights(xp), self, xp.float())[..., :h, :w]
        off = self.offset_net(xp)
        return self.deblur_net(xp, off)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """latest_net_deblur.pth (a plain state dict of DMPHN_decoder_offset) -> our state dict: same names, float32."""
    return {k: v.float().contiguous() for k, v in sd.items()}
