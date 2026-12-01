"""The full network of MSFS-Net: MSFSNet (encoder.py, then the decoder; restore() of dbis/restore.py) and fold()
(the authors' checkpoint -> the state dict of MSFSNet). See dbis/msfsnet/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.conv import default_conv
from .blocks.mix import Mix
from .blocks.rcab import DBlock
from .encoder import MSFSNetEncoder, tlc_window


class MSFSNet(Restorer, MSFSNetEncoder):
    """FreNet(8, 30) of the authors (models/freNet.py), its first output `predict` = blur + tail_(y_1) only.
    tlc=False: plain MSFS-Net (build_net); tlc=True: MSFS-Net-Local (build_arch_net = MPRNetLocal(base_size=384)), whose
    channel attention averages over fixed windows (96 px at 1/4, 192 px at 1/2). forward(x): [B, 3, H, W] in [0, 1],
    replicate-padded to a multiple of 4 and cropped back, as the benchmark runs it. Defaults of restore: whole frame,
    batch 1, fp16 autocast (the benchmark's quality precision for every row of the family)."""
    kind = "image"
    train_checkpoint = ("RCAB", "ResBlock", "OctBlock")

    def __init__(self, num_rcab=30, tlc=False, mult=4):
        super().__init__(num_rcab, tlc, mult)
        c = 64
        self.Decoder = nn.ModuleList([DBlock(2 * c, num_rcab, tlc_window(tlc, 2)),
                                      DBlock(2 * c, num_rcab, tlc_window(tlc, 1))])
        self.tail_ = default_conv(c, 3, 1)
        self.mix1, self.mix2 = Mix(-1), Mix(-0.6)
        # training-only heads of the authors (multi-scale outputs, feature loss); kept so the checkpoint loads strictly
        self.changeChannel_ = default_conv(c, c // 2, 1)
        self.conv_2_ = default_conv(c, 3, 1)
        self.conv_4 = default_conv(c, 3, 1)

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16")

    def forward(self, blur):
        h, w = blur.shape[-2:]
        blur = self._pad_input(blur)
        x_1, down_1, x_2, down_2, lat = self.encode(blur)
        _, _, y_4 = self.octblock[3](lat)
        up1 = self.Decoder[0](torch.cat([down_2, self.mix1(down_2, y_4)], dim=1))
        _, _, y_2 = self.octblock[4](up1)
        up2 = self.Decoder[1](torch.cat([down_1, self.mix2(down_1, y_2)], dim=1))
        _, _, y_1 = self.octblock[5](up2)
        return (blur + self.tail_(y_1))[..., :h, :w]


def fold(sd):
    """The authors' checkpoint (dict with key "model": model.pkl / model_J.pkl / model_R.pkl) -> the state dict of
    MSFSNet: the same names and tensors ("module." prefixes stripped); nothing is folded."""
    sd = sd.get("model", sd)
    return {(k[7:] if k.startswith("module.") else k): (v.float().contiguous() if v.is_floating_point() else v)
            for k, v in sd.items()}
