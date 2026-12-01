"""The full network of Motion-ETR: MotionETR (offset_net predicts the exposure trajectory, deblur_net is the DMPHN 1-2-4
network whose decoders sample along it) and fold() (the authors' checkpoint -> our state dict, an identity)."""
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.dmphn import DMPHN_decoder_offset_001
from .encoder import MotionETREncoder


class MotionETR(Restorer, MotionETREncoder):
    """DMPHN_decoder_offset(3, nf=16, n_offset=15, 'quad') of the authors (MANet of deblur_model_MA_offset_pre).
    forward(x [B, 3, H, W] in [0, 1]) -> the restored image, unclamped. Any H, W: replicate-padded to a multiple of 8
    inside and cropped back, as the benchmark adapter runs it (the authors' test pads nothing; GoPro 1280x720 is
    already a multiple of 8). restore() defaults: whole frame, batch 1, fp16 autocast (the benchmark preset)."""
    kind = "image"
    train_checkpoint = ("ResnetBlock_woNorm", "Encoder", "Decoder_offset001")

    def __init__(self, nf=16, n_offset=15):
        super().__init__(nf, n_offset)
        self.deblur_net = DMPHN_decoder_offset_001()

    def _defaults(self):        # the benchmark preset: whole frame, batch 1, fp16 autocast (its meta.json precision)
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        off = self.offset_net(xp)
        return self.deblur_net(xp, off)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """latest_net_deblur.pth (a plain state dict of DMPHN_decoder_offset) -> our state dict: same names, float32."""
    return {k: v.float().contiguous() for k, v in sd.items()}
