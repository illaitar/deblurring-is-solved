"""The encoder of CATF: the CNN patch embedding (img2feats) that turns every input frame into 256 channels at 1/4. The
full network (net.py, CATF) subclasses it, so its weights keep their name img2feats."""
import torch.nn as nn
import torch.nn.functional as F


class CATFEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1]) -> [features (n, 256, h/4, w/4)]; h and w are replicate-padded to a multiple
    of 16 first, as the benchmark pads the network's input."""

    def __init__(self, in_channels=3, inner_channels=256, **_):
        super().__init__()
        c = inner_channels
        self.img2feats = nn.Sequential(nn.Conv2d(in_channels, c // 4, 3, 2, 1), nn.LeakyReLU(0.1),
                                       nn.Conv2d(c // 4, c // 2, 3, 2, 1), nn.LeakyReLU(0.1),
                                       nn.Conv2d(c // 2, c, 3, 1, 1), nn.LeakyReLU(0.1))
        self.down_times = 4
        self.padder_size = 16
        self.feature_info = [{"num_chs": c, "reduction": 4, "module": "img2feats"}]

    def pad(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.padder_size, -w % self.padder_size
        if ph == 0 and pw == 0:
            return x
        shp = x.shape
        y = F.pad(x.reshape(-1, *shp[-3:]), (0, pw, 0, ph), mode="replicate")
        return y.reshape(*shp[:-2], h + ph, w + pw)

    def forward(self, x):
        return [self.img2feats(self.pad(x))]
