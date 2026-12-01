"""The encoder of PVDNet: BIMNet (flow from the current blurry frame to the previous one), the pixel volume of the
previous restored frame, and the restoration network's encoder (to 1/4). The full network (net.py, PVDNet) subclasses
it, so the weights keep the authors' names (BIMNet.*, PVDNet.*)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.bimnet import BIMNet
from .blocks.pixel_volume import pixel_volume
from .blocks.restoration import Restoration


class PVDNetEncoder(nn.Module):
    """forward(I_prev, I_curr, I_next, I_prev_deblurred: (b, 3, h, w) in [-1, 1]) -> [64 ch at 1 (d0), 64 at 1/2 (d1),
    128 at 1/4 (temp)]."""

    def __init__(self, PV_ksize=5, **_):
        super().__init__()
        self.PV_ksize = PV_ksize
        self.BIMNet = BIMNet()
        self.PVDNet = Restoration(PV_ksize ** 2)
        self.feature_info = [{"num_chs": 64, "reduction": 1, "module": "PVDNet.d0"},
                             {"num_chs": 64, "reduction": 2, "module": "PVDNet.d1"},
                             {"num_chs": 128, "reduction": 4, "module": "PVDNet.temp"}]

    def volume(self, I_prev, I_curr, I_prev_deblurred):
        """The authors' DeblurNet.forward up to the pixel volume (frames cropped to a multiple of 32 for BIMNet)."""
        _, _, h, w = I_curr.shape
        rh, rw = h - h % 32, w - w % 32
        flow = self.BIMNet((I_curr[:, :, :rh, :rw] + 1.0) / 2.0, (I_prev[:, :, :rh, :rw] + 1.0) / 2.0)
        flow = F.interpolate(flow, size=(rh, rw), mode="bilinear", align_corners=False)
        if rh != h or rw != w:
            flow = F.pad(flow, (0, w - rw, 0, h - rh, 0, 0, 0, 0))
        return pixel_volume(I_prev_deblurred, flow, I_curr, self.PV_ksize)

    def forward(self, I_prev, I_curr, I_next, I_prev_deblurred):
        return self.PVDNet.encode(self.volume(I_prev, I_curr, I_prev_deblurred), I_prev, I_curr, I_next)
