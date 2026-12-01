"""The per-frame encoder of EDVR: the pre-deblur module (or the first conv), the feature extraction blocks and the
three-level feature pyramid, before PCD alignment. EDVR (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn

from .blocks.predeblur import PredeblurModule
from .blocks.resblock import make_layer


class EDVREncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1]) -> [L1, L2, L3] features of each frame (num_feat channels at 1/r, 1/2r, 1/4r of
    the frame, r = 4 with hr_in, else 1). h, w must be multiples of 16 (hr_in) or 4, as the authors assert."""

    def __init__(self, num_in_ch=3, num_feat=128, num_extract_block=5, hr_in=True, with_predeblur=True, **_):
        super().__init__()
        self.hr_in, self.with_predeblur = hr_in, with_predeblur
        if with_predeblur:
            self.predeblur = PredeblurModule(num_feat=num_feat, hr_in=hr_in)
            self.conv_1x1 = nn.Conv2d(num_feat, num_feat, 1, 1)
        else:
            self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.feature_extraction = make_layer(num_extract_block, num_feat)
        self.conv_l2_1 = nn.Conv2d(num_feat, num_feat, 3, 2, 1)
        self.conv_l2_2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_l3_1 = nn.Conv2d(num_feat, num_feat, 3, 2, 1)
        self.conv_l3_2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        r = 4 if (hr_in and with_predeblur) else 1
        self.feature_info = [{"num_chs": num_feat, "reduction": r, "module": "feature_extraction"},
                             {"num_chs": num_feat, "reduction": 2 * r, "module": "conv_l2_2"},
                             {"num_chs": num_feat, "reduction": 4 * r, "module": "conv_l3_2"}]

    def encode(self, x):
        if self.with_predeblur:
            f1 = self.conv_1x1(self.predeblur(x))
        else:
            f1 = self.lrelu(self.conv_first(x))
        f1 = self.feature_extraction(f1)
        f2 = self.lrelu(self.conv_l2_2(self.lrelu(self.conv_l2_1(f1))))
        f3 = self.lrelu(self.conv_l3_2(self.lrelu(self.conv_l3_1(f2))))
        return [f1, f2, f3]

    def forward(self, x):
        return self.encode(x)
