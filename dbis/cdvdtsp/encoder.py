"""The encoders (first halves) of CDVD-TSP and CDVD-TSPNL. The full networks (net.py) subclass them, so their modules
keep the authors' names in the weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.attention import GlobalAttention
from .blocks.propagation import Extractor2DRes
from .blocks.pwcnet import FlowPWC
from .blocks.spynet import SpyNet
from .blocks.unet import ReconsVideo


def mean_filter(img, n_channel, kernel_size=5):
    """utils.calc_meanFilter: a k x k box filter, zero padding, one channel at a time (as the authors)."""
    mf = torch.full((1, 1, kernel_size, kernel_size), 1.0 / (kernel_size * kernel_size), device=img.device,
                    dtype=torch.float32).type_as(img)
    new_img = torch.zeros_like(img)
    for i in range(n_channel):
        new_img[:, i:i + 1, :, :] = F.conv2d(img[:, i:i + 1, :, :], mf, bias=None, stride=1, padding=kernel_size // 2)
    return new_img


class CDVDTSPEncoder(nn.Module):
    """flow_net (PWC-Net) and recons_net (the reconstruction U-Net shared by both cascade stages).
    forward(x (b, 5, 3, h, w)) -> the encoder features of the first stage's reconstruction of the centre frame:
    [inBlock (32, 1), encoder_first (64, 1/2), encoder_second (128, 1/4)]."""

    def __init__(self, n_resblock=3, n_feat=32, **_):
        super().__init__()
        self.flow_net = FlowPWC()
        self.recons_net = ReconsVideo(3, 3, 3, n_resblock, n_feat, extra_channels=1)
        self.feature_info = [{"num_chs": n_feat, "reduction": 1, "module": "recons_net.inBlock"},
                             {"num_chs": 2 * n_feat, "reduction": 2, "module": "recons_net.encoder_first"},
                             {"num_chs": 4 * n_feat, "reduction": 4, "module": "recons_net.encoder_second"}]

    def get_masks(self, img_list, flow_mask_list):
        """The temporal sharpness prior (CDVD_TSP.get_masks, is_mask_filter=True)."""
        n = len(img_list)
        img_list = [mean_filter(im.detach(), 3, 5) for im in img_list]
        mid = img_list[n // 2]
        diff = torch.zeros_like(mid)
        for i in range(n):
            diff = diff + (img_list[i] - mid).pow(2)
        diff = diff / (2 * 1.0 * 1.0)
        diff = torch.sqrt(torch.sum(diff, dim=1, keepdim=True))
        luck = torch.exp(-diff)
        sum_mask = torch.ones_like(flow_mask_list[0])
        for i in range(n):
            sum_mask = sum_mask * flow_mask_list[i]
        sum_mask = (torch.sum(sum_mask, dim=1, keepdim=True) > 0).float()
        return luck * sum_mask

    def stage_input(self, prev, cur, nxt):
        """Warp prev and nxt to cur, concat with cur and the sharpness prior -> the 10-channel U-Net input."""
        w0, m0 = self.flow_net(cur, prev)
        w2, m2 = self.flow_net(cur, nxt)
        one = torch.ones_like(m0)
        luck = self.get_masks([w0, cur, w2], [m0, one, m2])
        return torch.cat([w0, cur, w2, luck], dim=1)

    def forward(self, x):
        return self.recons_net.encode(self.stage_input(x[:, 1], x[:, 2], x[:, 3]))


class CDVDTSPNLEncoder(nn.Module):
    """spynet, extractor_2dres, the non-local attention (with its down / up 3-D convs) of one stage.
    forward(lrs (b, t, 3, h, w)) -> [extractor features (b, c, t, h, w), attention output (b, t, c, h/2, w/2),
    their sum at full size (b, t, c, h, w)]."""

    def __init__(self, num_feat=64, **_):
        super().__init__()
        self.spynet = SpyNet()
        self.global_attention = GlobalAttention(num_feat)
        self.conv_downsample = nn.Conv3d(num_feat, num_feat, (3, 3, 3), (1, 2, 2), (1, 1, 1))
        self.conv_upsample = nn.ConvTranspose3d(num_feat, num_feat, (3, 4, 4), (1, 2, 2), (1, 1, 1))
        self.extractor_2dres = Extractor2DRes(3, num_feat, 3)
        self.feature_info = [{"num_chs": num_feat, "reduction": 1, "module": "extractor_2dres"},
                             {"num_chs": num_feat, "reduction": 2, "module": "global_attention"},
                             {"num_chs": num_feat, "reduction": 1, "module": "conv_upsample (+ extractor)"}]

    def encode(self, lrs):
        f = self.extractor_2dres(lrs)
        a = self.global_attention(self.conv_downsample(f).permute(0, 2, 1, 3, 4))
        out = (f + self.conv_upsample(a.permute(0, 2, 1, 3, 4))).permute(0, 2, 1, 3, 4)
        return [f, a, out]

    def forward(self, lrs):
        return self.encode(lrs)
