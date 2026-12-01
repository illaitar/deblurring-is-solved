"""The encoder of FGST: SPyNet flows, the embedding and the two encoder stages with their patch merging, up to the
bottleneck input. The full network (net.py, FGST) subclasses it, so its modules keep the authors' names."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.attention import FGABs
from .blocks.common import ResidualBlocksWithInputConv
from .blocks.spynet import SPyNet


class FGSTEncoder(nn.Module):
    """forward(x (n, t, 3, h, w) in [0, 1], h and w multiples of 12) -> [encoder1 (n, t, dim, h, w), encoder2
    (n, t, 2 dim, h/2, w/2), bottleneck input (n, t, 4 dim, h/4, w/4)] (lists over t inside encode())."""

    def __init__(self, dim=32, **_):
        super().__init__()
        self.dim = dim
        self.cpu_cache_length = 30
        self.emb_dim = 32
        self.window_size = [3, 3, 3]
        self.spynet = SPyNet()
        self.embedding = ResidualBlocksWithInputConv(3, dim, 5)
        self.encoder_1 = FGABs(dim, self.emb_dim, self.window_size, heads=2, dim_head=32, num_resblocks=5,
                               num_FGAB=1, reverse=[False], shift=[False])
        self.parchmerge_1 = nn.Conv2d(dim, dim * 2, 4, 2, 1, bias=False)
        self.encoder_2 = FGABs(dim * 2, self.emb_dim * 2, self.window_size, heads=4, dim_head=32, num_resblocks=5,
                               num_FGAB=1, reverse=[False], shift=[False])
        self.parchmerge_2 = nn.Conv2d(dim * 2, dim * 4, 4, 2, 1, bias=False)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "parchmerge_2"}]

    def compute_flow(self, lqs):
        """The authors' compute_flow: per pair (i, i+1) backward = spynet(i, i+1), forward = spynet(i+1, i), and their
        x1/2, x1/4 average-pooled versions divided by 2 per level."""
        fl = {k: [] for k in ("forward", "backward", "forward_ds2", "backward_ds2", "forward_ds4", "backward_ds4")}
        for i in range(lqs.shape[1] - 1):
            a, b = lqs[:, i], lqs[:, i + 1]
            bw = self.spynet(a, b)
            fw = self.spynet(b, a)
            bw2 = F.avg_pool2d(bw, kernel_size=2, stride=2) / 2.0
            fw2 = F.avg_pool2d(fw, kernel_size=2, stride=2) / 2.0
            bw4 = F.avg_pool2d(bw2, kernel_size=2, stride=2) / 2.0
            fw4 = F.avg_pool2d(fw2, kernel_size=2, stride=2) / 2.0
            for k, v in zip(fl, (fw, bw, fw2, bw2, fw4, bw4)):
                fl[k].append(v)
        return fl

    def encode(self, lqs):
        n, t, _, h, w = lqs.shape
        flows = self.compute_flow(lqs)
        if t > self.cpu_cache_length:     # the authors' cpu_cache path embeds frame by frame (same values, other kernels)
            e = [self.embedding(lqs[:, i]) for i in range(t)]
        else:
            e = self.embedding(lqs.flatten(0, 1)).view(n, t, self.dim, h, w)
            e = [e[:, i] for i in range(t)]
        e1 = self.encoder_1(e, flows["forward"], flows["backward"])
        e2 = self.encoder_2([self.parchmerge_1(f) for f in e1], flows["forward_ds2"], flows["backward_ds2"])
        bott = [self.parchmerge_2(f) for f in e2]
        return flows, e1, e2, bott

    def forward(self, x):
        _, e1, e2, bott = self.encode(x)
        return [torch.stack(f, dim=1) for f in (e1, e2, bott)]
